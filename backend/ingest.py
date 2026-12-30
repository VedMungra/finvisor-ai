"""Turns a document into searchable chunks.

Run directly to load the sample reports in data/, or to remove a document that has no user (a
sample, or an upload from before owners were recorded):

    python ingest.py
    python ingest.py --remove old_report.pdf
"""
import io
import logging
import re
import sys
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pypdf import PdfReader

from retriever import get_retriever_instance
from settings import DATA_DIR, SHARED_OWNER, UNKNOWN_OWNER

logger = logging.getLogger("Ingest")

# The embedding model reads 512 tokens. 1,200 characters of prose is about 300.
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 120

HEADINGS = [("#", "Company"), ("##", "Fiscal_Quarter"), ("###", "Section")]


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extracts a PDF's text with a "### Page N" heading per page, so that chunks follow page
    boundaries and answers can cite the page. Returns "" for a scanned PDF."""
    pages = []
    for number, page in enumerate(PdfReader(io.BytesIO(file_bytes)).pages, 1):
        # A "#" that starts a line, such as a table's number column, is not a heading.
        text = re.sub(r"(?m)^\s*#+(?=\s|$)", "", page.extract_text() or "").strip()
        if text:
            pages.append(f"### Page {number}\n\n{text}")
    return "\n\n".join(pages)


def split_document(text: str, source: str) -> list:
    """Splits a document at its headings, then splits long sections by length.

    Each chunk starts with the headings it sits under. Without them a paragraph under
    "NVIDIA > Guidance" never mentions NVIDIA, and a question about NVIDIA's guidance misses it.
    In evaluate_retrieval.py this found the right passage for 24 of 24 questions instead of 19.
    """
    sections = MarkdownHeaderTextSplitter(HEADINGS, strip_headers=False).split_text(text)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_CHARS, chunk_overlap=CHUNK_OVERLAP, separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(sections)
    for chunk in chunks:
        path = [chunk.metadata[name] for _, name in HEADINGS if chunk.metadata.get(name)]
        if "Company" not in chunk.metadata:
            path.insert(0, Path(source).stem.replace("_", " "))
        chunk.metadata["heading"] = " > ".join(path)
        chunk.page_content = f"{chunk.metadata['heading']}\n{chunk.page_content}"
    return chunks


def process_and_ingest(text: str, source_metadata: dict, user_id: str = SHARED_OWNER) -> int:
    """Indexes a document for one user and returns the number of chunks. Uploading the same
    filename again replaces that user's earlier version."""
    source = source_metadata["source"]
    chunks = split_document(text, source)
    for position, chunk in enumerate(chunks):
        chunk.metadata.update(source_metadata, user_id=user_id, position=position)

    vectorstore = get_retriever_instance().vectorstore
    old_ids = _chunk_ids(source, user_id)
    vectorstore.add_documents(documents=chunks)
    # Only once the new version is stored, so that a failed upload loses nothing.
    if old_ids:
        try:
            vectorstore.delete(ids=old_ids)
        except Exception as e:
            logger.warning(f"Could not remove the old chunks of '{source}': {e}")
    logger.info(f"Indexed '{source}' as {len(chunks)} chunk(s).")
    return len(chunks)


def _chunk_ids(source_filename: str, user_id: str) -> list:
    where = {"$and": [{"user_id": user_id}, {"source": source_filename}]}
    return get_retriever_instance().vectorstore.get(where=where, include=[])["ids"]


def remove_document(source_filename: str, user_id: str = SHARED_OWNER) -> int:
    """Deletes one owner's chunks for a document. Returns how many there were."""
    ids = _chunk_ids(source_filename, user_id)
    if ids:
        get_retriever_instance().vectorstore.delete(ids=ids)
    return len(ids)


def ingest_directory(directory: Path) -> None:
    """Loads every Markdown and PDF file in a folder as a shared document."""
    files = sorted(p for p in Path(directory).rglob("*") if p.suffix.lower() in (".md", ".pdf"))
    if not files:
        print(f"No Markdown or PDF files found in {directory}")
    for path in files:
        is_pdf = path.suffix.lower() == ".pdf"
        text = extract_text_from_pdf(path.read_bytes()) if is_pdf else path.read_text(encoding="utf-8")
        if text.strip():
            print(f"{path.name}: {process_and_ingest(text, {'source': path.name})} chunks")
        else:
            print(f"{path.name}: skipped, no text found")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--remove":
        removed = sum(remove_document(sys.argv[2], owner) for owner in (SHARED_OWNER, UNKNOWN_OWNER))
        print(f"Removed {removed} chunk(s) of '{sys.argv[2]}'.")
    else:
        ingest_directory(DATA_DIR)
