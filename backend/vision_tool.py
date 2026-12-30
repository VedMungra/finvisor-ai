"""Vision Tool: lets the agent "look at" a page of an uploaded PDF instead of only reading pypdf's
plain-text extraction of it."""
import logging

logger = logging.getLogger("VisionTool")

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

DEFAULT_DPI = 100
MAX_RENDER_PIXELS = 2_200_000
MAX_PNG_BYTES = 3_500_000
MIN_ZOOM = 0.2


def _render_pdf_page_to_png_bytes(
    pdf_bytes: bytes,
    page_number: int,
    dpi: int = DEFAULT_DPI,
    max_pixels: int = MAX_RENDER_PIXELS,
    max_bytes: int = MAX_PNG_BYTES,
) -> bytes:
    """Renders a single 1-indexed page of an in-memory PDF to PNG bytes using PyMuPDF."""
    import fitz  # PyMuPDF

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        if page_number < 1 or page_number > doc.page_count:
            raise ValueError(
                f"Page {page_number} out of range (document has {doc.page_count} pages)."
            )
        page = doc.load_page(page_number - 1)

        zoom = max(dpi, 1) / 72  # PDF default is 72 DPI
        rect = page.rect
        width_pt = max(float(rect.width), 1.0)
        height_pt = max(float(rect.height), 1.0)

        projected_pixels = (width_pt * zoom) * (height_pt * zoom)
        if projected_pixels > max_pixels:
            scale = (max_pixels / projected_pixels) ** 0.5
            new_zoom = max(zoom * scale, MIN_ZOOM)
            logger.info(
                f"Page {page_number} is {width_pt:.0f}x{height_pt:.0f}pt; capping render at "
                f"{max_pixels / 1e6:.1f}MP (zoom {zoom:.2f} -> {new_zoom:.2f}) to stay inside "
                f"provider request-size limits."
            )
            zoom = new_zoom

        png = None
        for attempt in range(4):
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
            png = pix.tobytes("png")
            if len(png) <= max_bytes or zoom <= MIN_ZOOM:
                break
            zoom = max(zoom * 0.7, MIN_ZOOM)
            logger.info(
                f"Rendered page {page_number} is {len(png) / 1e6:.1f}MB (> "
                f"{max_bytes / 1e6:.1f}MB cap); re-rendering at zoom {zoom:.2f} "
                f"(attempt {attempt + 2})."
            )
        return png
    finally:
        doc.close()


def _coerce_page_number(page_number) -> int:
    """LLM-generated tool arguments arrive as whatever the model felt like emitting -- "12", 12.0,
    or "page 12"."""
    if isinstance(page_number, bool):
        raise ValueError(f"Invalid page number: {page_number!r}")
    if isinstance(page_number, int):
        return page_number
    if isinstance(page_number, float):
        return int(page_number)
    import re
    match = re.search(r"-?\d+", str(page_number))
    if not match:
        raise ValueError(f"Invalid page number: {page_number!r}")
    return int(match.group(0))


@tool
def analyze_document_visually(
    source_filename: str, page_number: int, question: str, config: RunnableConfig
) -> str:
    """
    Visually inspects a specific page of an uploaded PDF using vision-capable AI. Use this
    when a question is about a table, chart, figure, or scanned content that the plain-text
    retrieval context doesn't answer cleanly -- e.g. "what does the segment revenue table on
    page 12 show" or "summarize the chart on page 4".

    CRITICAL INSTRUCTION: Do NOT use this tool in a loop to read every page of a document.
    Do NOT use this tool for general text summarization. ONLY use this tool when the user
    explicitly asks about a specific table or chart on a specific page.

    Args:
        source_filename: The exact filename of the previously uploaded PDF (as shown by the
            /documents endpoint).
        page_number: 1-indexed page number to inspect.
        question: What you want to know about that page.
    """
    try:
        page_number = _coerce_page_number(page_number)
    except Exception:
        return (
            f"Error: '{page_number}' is not a valid page number. Provide a 1-indexed integer "
            f"page number, e.g. 12."
        )

    if not source_filename or not str(source_filename).strip():
        return (
            "Error: no source_filename was provided. Pass the exact filename of an uploaded "
            "PDF (as listed by the /documents endpoint)."
        )

    try:
        from mongo_storage import load_pdf
        from retriever import get_retriever_instance
        from settings import SHARED_OWNER

        # The model chooses source_filename, so check that this user can read the document.
        user_id = (config.get("configurable") or {}).get("user_id") or SHARED_OWNER
        owner = get_retriever_instance().owner_of(source_filename, user_id)
        pdf_bytes = load_pdf(source_filename, owner) if owner else None
    except Exception as e:
        logger.error(f"Failed to load PDF '{source_filename}' from storage: {e}", exc_info=True)
        return (
            f"Error: could not load '{source_filename}' from document storage ({e}). The "
            f"document store may be unavailable -- answer from the retrieved text context "
            f"instead."
        )

    if not pdf_bytes:
        return (
            f"Error: original PDF for '{source_filename}' is not available for visual "
            f"inspection (it may have been uploaded before visual analysis was enabled, or "
            f"the filename doesn't match exactly)."
        )

    try:
        png_bytes = _render_pdf_page_to_png_bytes(pdf_bytes, page_number)
    except Exception as e:
        logger.error(f"Failed to render page {page_number} of {source_filename}: {e}")
        return f"Error rendering page {page_number} of '{source_filename}': {e}"

    if not png_bytes:
        return (
            f"Error: page {page_number} of '{source_filename}' rendered to an empty image and "
            f"cannot be analyzed visually."
        )

    prompt_text = (
        "You are assisting a financial analyst. Carefully read this document page, "
        "paying special attention to any tables, charts, or figures -- extract exact "
        "numbers where visible. Then answer the question.\n\n"
        f"Question: {question}"
    )

    logger.info(
        f"Analyzing page {page_number} of {source_filename} "
        f"({len(png_bytes) / 1024:.0f}KB PNG)..."
    )
    try:
        from llm_config import invoke_vision_with_fallback, content_to_text
        response_text, provider = invoke_vision_with_fallback(png_bytes, prompt_text)
    except Exception as e:
        logger.error(f"Vision analysis failed for page {page_number} of {source_filename}: {e}")
        return (
            f"Error: visual analysis of page {page_number} of '{source_filename}' is "
            f"unavailable right now. {e} "
            f"Do not retry this tool; answer from the retrieved text context instead, and say "
            f"clearly if the answer isn't available there."
        )

    text = response_text if isinstance(response_text, str) else content_to_text(response_text)
    if not text or not text.strip():
        return (
            f"Error: the vision model ({provider}) returned an empty analysis for page "
            f"{page_number} of '{source_filename}'."
        )

    logger.info(f"Page {page_number} of {source_filename} analyzed successfully via {provider}.")
    return text
