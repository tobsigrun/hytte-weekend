import base64
import logging
from app.models import FileAttachment

logger = logging.getLogger(__name__)


def decode_files(files: list[FileAttachment] | None) -> list[dict]:
    """Decode base64 file attachments into usable dicts."""
    if not files:
        return []
    result = []
    for f in files:
        try:
            raw = base64.b64decode(f.content)
            result.append({
                "filename": f.filename,
                "bytes": raw,
                "text": raw.decode("utf-8", errors="ignore"),
            })
        except Exception as e:
            logger.warning(f"Could not decode file {f.filename}: {e}")
    return result
