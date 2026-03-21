import base64
import io
import logging
from app.models import FileAttachment

logger = logging.getLogger(__name__)


def _extract_pdf_text(raw: bytes) -> str:
    """Extract text from PDF bytes using pypdf."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
        return "\n".join(pages)
    except Exception as e:
        logger.warning(f"pypdf extraction failed: {e}")
        return raw.decode("utf-8", errors="ignore")


def decode_files(files: list[FileAttachment] | None) -> list[dict]:
    """Decode base64 file attachments into usable dicts."""
    if not files:
        return []
    result = []
    for f in files:
        try:
            raw = base64.b64decode(f.get_content())
            filename_lower = (f.filename or "").lower()
            if filename_lower.endswith(".pdf"):
                text = _extract_pdf_text(raw)
            else:
                text = raw.decode("utf-8", errors="ignore")
            result.append({
                "filename": f.filename,
                "bytes": raw,
                "text": text,
            })
        except Exception as e:
            logger.warning(f"Could not decode file {f.filename}: {e}")
    return result
