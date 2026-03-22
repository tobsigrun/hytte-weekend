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
        import pdfplumber
        text_parts = []
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages):
                t = page.extract_text()
                if t:
                    text_parts.append(f"--- Page {i+1} ---\n{t}")
                # Also try tables
                tables = page.extract_tables()
                for table in tables:
                    for row in table:
                        text_parts.append(" | ".join(str(c) for c in row if c))
        return "\n".join(text_parts) if text_parts else "[PDF appears empty or scanned]"
    except ImportError:
        return _extract_pdf_fallback(path)
    except Exception as e:
        log.warning(f"pdfplumber failed: {e}")
        return _extract_pdf_fallback(path)


def _extract_pdf_fallback(path: str) -> str:
    """Fallback: try PyPDF2"""
    try:
        import PyPDF2
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            parts = []
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    parts.append(t)
        return "\n".join(parts) if parts else "[Could not extract PDF text]"
    except Exception as e:
        return f"[PDF extraction failed: {e}]"