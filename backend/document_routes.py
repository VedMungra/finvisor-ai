"""Uploading, listing and deleting documents."""
import logging
import os
from typing import Any, List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

import db
from agent import get_primary_llm
from auth import get_current_user
from ingest import extract_text_from_pdf, process_and_ingest, remove_document
from mongo_storage import delete_pdf, save_pdf
from retriever import SHARED_OWNER
from settings import MAX_UPLOAD_MB, SUGGEST_TIMEOUT_SECONDS
from web import chat_limit, dependency_error, run_with_timeout, search_index, upload_limit

logger = logging.getLogger("API")
router = APIRouter()

MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".md", ".txt"}


@router.get("/documents")
def get_documents(user: dict = Depends(get_current_user)):
    """Lists the documents this user can read: their own and the shared samples. Sorted so
    the sidebar ordering is stable between reloads -- a Python set's iteration order is not."""
    try:
        retriever = search_index()
        data = retriever.vectorstore.get(
            where=retriever.visible_filter(user["user_id"]), include=["metadatas"]
        )
        sources, own = set(), set()
        for m in data.get("metadatas") or []:
            name = (m or {}).get("source")
            if isinstance(name, str) and name:
                sources.add(name)
                if m.get("user_id") == user["user_id"]:
                    own.add(name)
        return {"documents": sorted(sources), "deletable": sorted(own)}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching documents: {e}", exc_info=True)
        raise dependency_error(e, "Could not list documents")


def _purge(filename: str, user_id: str) -> int:
    """Removes one user's document from every store. Chunks go first: they are what answers are
    built from, so a failure later must not leave a "deleted" document still being quoted."""
    chunks = remove_document(filename, user_id)
    delete_pdf(filename, user_id)
    db.delete_document_metadata(filename, user_id)
    return chunks


@router.delete("/documents/{filename}")
def delete_document(filename: str, user: dict = Depends(get_current_user)):
    """Deletes one of the user's own documents."""
    try:
        owner = search_index().owner_of(filename, user["user_id"])
        if owner == SHARED_OWNER:
            raise HTTPException(status_code=403, detail="Sample documents can't be deleted.")
        if owner is None:
            raise HTTPException(status_code=404, detail=f"You have no document named '{filename}'.")
        chunks = _purge(filename, user["user_id"])
        logger.info(f"Deleted '{filename}' ({chunks} chunks).")
        return {"message": f"Document '{filename}' deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting document '{filename}': {e}", exc_info=True)
        raise dependency_error(e, f"Could not delete document '{filename}'")


@router.delete("/documents")
def clear_documents(user: dict = Depends(get_current_user)):
    """Deletes all of the user's own documents, everywhere they are stored."""
    try:
        user_id = user["user_id"]
        data = search_index().vectorstore.get(where={"user_id": user_id}, include=["metadatas"])
        names = {(m or {}).get("source") for m in data.get("metadatas") or []} - {None}
        for name in names:
            _purge(name, user_id)
        db.delete_all_document_metadata(user_id)
        logger.info(f"Cleared {len(names)} document(s).")
        return {"message": f"Deleted {len(names)} document{'' if len(names) == 1 else 's'}"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error clearing documents: {e}", exc_info=True)
        raise dependency_error(e, "Could not clear your documents")


@router.get("/documents/stats")
def document_stats(user: dict = Depends(get_current_user)):
    """Returns per-document metadata (chunk counts, upload times, whether vision analysis is
    available) from MongoDB -- distinct from /documents, which only lists filenames present in
    ChromaDB."""
    try:
        return {"documents": db.get_all_documents(user["user_id"])}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching document stats: {e}", exc_info=True)
        raise dependency_error(e, "Could not fetch document stats")


class SuggestedQuestions(BaseModel):
    questions: List[str] = Field(description="A list of 2 insightful questions")


def _normalise_questions(result: Any, filename: str) -> List[str]:
    """Coerces whatever the structured-output call returned into exactly two non-empty strings."""
    raw = getattr(result, "questions", None)
    if raw is None and isinstance(result, dict):
        raw = result.get("questions")

    questions: List[str] = []
    for item in raw or []:
        text = str(item).strip()
        if text and text not in questions:
            questions.append(text)

    defaults = [
        f"What are the most important financial takeaways in {filename}?",
        f"What risks or headwinds does {filename} flag for investors?",
    ]
    for default in defaults:
        if len(questions) >= 2:
            break
        if default not in questions:
            questions.append(default)

    return questions[:2]


@router.get("/suggest_questions")
def suggest_questions(
    filename: str = Query(..., min_length=1, description="The name of the document"),
    user: dict = Depends(get_current_user),
):
    """Suggests two starter questions for a specific uploaded document."""
    chat_limit.spend(user["user_id"])
    try:
        docs = search_index().chunks_of(filename, user["user_id"])
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error reading chunks for {filename}: {e}", exc_info=True)
        raise dependency_error(e, "Could not read that document")

    if not docs:
        raise HTTPException(status_code=404, detail="Document not found or has no content.")

    # Take the first 3 chunks to give the LLM some context
    context_text = "\n\n".join(str(doc) for doc in docs[:3])

    prompt = f"""You are a financial research assistant. Based on the following excerpts from '{filename}', generate exactly 2 highly insightful, strategic questions that an investor might want to ask about this document.
The questions should be specific to the data or topics mentioned in the text.
Do not ask generic questions.

Context:
{context_text}"""

    try:
        structured_llm = get_primary_llm().with_structured_output(SuggestedQuestions)
        result = run_with_timeout(
            lambda: structured_llm.invoke(prompt),
            SUGGEST_TIMEOUT_SECONDS,
            "Question suggestion",
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error suggesting questions for {filename}: {e}", exc_info=True)
        raise dependency_error(e, "Could not suggest questions")

    return {"questions": _normalise_questions(result, filename)}


def _sanitise_upload_filename(raw_name: Optional[str]) -> str:
    """Validates the client-supplied filename and returns a safe basename."""
    name = (raw_name or "").strip()
    if not name:
        raise HTTPException(
            status_code=422,
            detail="The upload is missing a filename. Please re-select the file and try again.",
        )
    if "\x00" in name or any(ord(ch) < 32 for ch in name):
        raise HTTPException(status_code=400, detail="Filename contains invalid characters.")
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(
            status_code=400,
            detail="Filename must not contain path separators or '..'.",
        )

    name = os.path.basename(name)
    if not name or name in (".", ".."):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    if len(name) > 200:
        raise HTTPException(status_code=400, detail="Filename is too long (max 200 characters).")

    extension = os.path.splitext(name)[1].lower()
    if extension not in ALLOWED_UPLOAD_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_UPLOAD_EXTENSIONS))
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{extension or 'unknown'}'. Allowed types: {allowed}.",
        )
    return name


def _decode_text_upload(content: bytes, filename: str) -> str:
    """Decodes a non-PDF upload to text without ever raising UnicodeDecodeError."""
    if b"\x00" in content:
        raise HTTPException(
            status_code=415,
            detail=f"'{filename}' looks like a binary file, not text. Upload a PDF, "
                   f"Markdown or plain-text document.",
        )

    for encoding in ("utf-8", "utf-8-sig", "cp1252"):
        try:
            text = content.decode(encoding)
            if encoding != "utf-8":
                logger.warning(f"'{filename}' was not valid UTF-8; decoded as {encoding}.")
            return text
        except UnicodeDecodeError:
            continue

    raise HTTPException(
        status_code=415,
        detail=f"'{filename}' could not be decoded as text. Re-save it as UTF-8 and try again.",
    )


@router.post("/ingest")
def ingest_document(file: UploadFile = File(...), user: dict = Depends(get_current_user)):
    """Chunks, embeds and stores an uploaded document, returning {"message", "chunk_count"}."""
    upload_limit.spend(user["user_id"])
    filename = _sanitise_upload_filename(getattr(file, "filename", None))
    logger.info(f"Received document for ingestion: {filename}")

    # Some Starlette versions leave the spooled file's cursor wherever the parser left it.
    try:
        file.file.seek(0)
    except Exception:
        pass

    declared_size = getattr(file, "size", None)
    if isinstance(declared_size, int) and declared_size > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"'{filename}' is larger than the {MAX_UPLOAD_MB} MB upload limit.",
        )

    try:
        content = file.file.read(MAX_UPLOAD_BYTES + 1)
    except Exception as e:
        logger.error(f"Could not read uploaded file {filename}: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail="Could not read the uploaded file.")

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"'{filename}' is larger than the {MAX_UPLOAD_MB} MB upload limit.",
        )
    if not content:
        raise HTTPException(status_code=422, detail=f"'{filename}' is empty.")

    is_pdf = filename.lower().endswith(".pdf")
    warnings: List[str] = []

    if is_pdf:
        try:
            text_content = extract_text_from_pdf(content)
        except HTTPException:
            raise
        except Exception as e:
            logger.warning(f"Could not parse PDF {filename}: {e}")
            raise HTTPException(
                status_code=422,
                detail=f"Could not read '{filename}' as a PDF (it may be corrupt or "
                       f"password-protected).",
            )
        if not text_content.strip():
            raise HTTPException(
                status_code=422,
                detail="No extractable text found in PDF. Scanned/image-only PDFs are not "
                       "supported by the text pipeline.",
            )

        try:
            save_pdf(filename, content, user["user_id"])
        except Exception as e:
            logger.warning(f"Could not store original PDF bytes for {filename}: {e}")
            warnings.append("the original PDF could not be archived, so page-level visual "
                            "analysis will be unavailable")
    else:
        text_content = _decode_text_upload(content, filename)
        if not text_content.strip():
            raise HTTPException(status_code=422, detail=f"'{filename}' contains no text.")

    source_meta = {"source": filename}

    try:
        chunk_count = process_and_ingest(text_content, source_meta, user["user_id"])
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error ingesting document {filename}: {e}", exc_info=True)
        raise dependency_error(e, f"Could not ingest '{filename}'")

    try:
        db.record_document(
            filename=filename,
            content_type="pdf" if is_pdf else "markdown",
            chunk_count=chunk_count,
            has_original_file=is_pdf,
            user_id=user["user_id"],
        )
    except Exception as e:
        # The chunks are already searchable at this point; failing the request now would be
        # actively misleading.
        logger.warning(f"Could not record document metadata for {filename}: {e}")
        warnings.append("document metadata could not be saved, so it won't appear in "
                        "/documents/stats")

    message = f"Added {filename}"
    if warnings:
        message += f" (note: {'; '.join(warnings)})"

    logger.info(f"Successfully ingested document: {filename} ({chunk_count} chunks)")
    return {"message": message, "chunk_count": chunk_count}
