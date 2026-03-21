"""
Extract text/data from PDF and image attachments.
"""
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def extract_text_from_file(path: str, mime_type: str) -> str:
    """Return a plain-text representation of the file contents."""
    p = Path(path)
    if not p.exists():
        return f"[File not found: {path}]"

    if mime_type == "application/pdf" or path.endswith(".pdf"):
        return _extract_pdf(path)
    elif mime_type.startswith("image/"):
        return f"[Image file: {p.name} — {p.stat().st_size} bytes. Use vision to read if needed.]"
    else:
        try:
            return p.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            return f"[Could not read file: {e}]"


def _extract_pdf(path: str) -> str:
    try:
        import fitz  # PyMuPDF — installed via pymupdf in requirements.txt
        doc = fitz.open(path)
        parts = []
        for i, page in enumerate(doc):
            t = page.get_text()
            if t and t.strip():
                parts.append(f"--- Page {i+1} ---\n{t.strip()}")
        doc.close()
        if parts:
            return "\n".join(parts)
        return "[PDF appears empty or image-only]"
    except Exception as e:
        log.warning(f"PyMuPDF failed: {e}")
        return f"[PDF extraction failed: {e}]"