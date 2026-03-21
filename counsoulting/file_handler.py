"""
File handler — Extract text/data from PDFs and images attached to tasks.
"""

import base64
import logging
from pathlib import Path

logger = logging.getLogger("files")


def process_files(files: list[dict]) -> str:
    """
    Process attached files and return extracted text content.
    Returns a string summary of all file contents.
    """
    if not files:
        return ""

    extracted_parts = []

    for f in files:
        filename = f.get("filename", "unknown")
        content_b64 = f.get("content_base64", "")

        if not content_b64:
            continue

        try:
            data = base64.b64decode(content_b64)
            filepath = Path(f"/tmp/{filename}")
            filepath.write_bytes(data)

            if filename.lower().endswith(".pdf"):
                text = extract_pdf_text(filepath)
                if text.strip():
                    extracted_parts.append(f"[PDF: {filename}]\n{text}")
                else:
                    # Return base64 for LLM vision
                    extracted_parts.append(f"[PDF: {filename} - no text extracted, may be scanned/image]")
            elif filename.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".webp")):
                extracted_parts.append(f"[Image: {filename} - content_base64 available for vision]")
            else:
                # Try reading as text
                try:
                    text = data.decode("utf-8")
                    extracted_parts.append(f"[File: {filename}]\n{text}")
                except UnicodeDecodeError:
                    extracted_parts.append(f"[Binary file: {filename}]")

        except Exception as e:
            logger.error(f"Error processing file {filename}: {e}")
            extracted_parts.append(f"[Error reading {filename}: {e}]")

    return "\n\n".join(extracted_parts)


def extract_pdf_text(filepath: Path) -> str:
    """Extract text from PDF using pymupdf."""
    try:
        import fitz  # pymupdf

        doc = fitz.open(str(filepath))
        pages = []
        for page in doc:
            pages.append(page.get_text())
        doc.close()
        return "\n---\n".join(pages)
    except ImportError:
        logger.warning("pymupdf not installed, trying pdfplumber")
        try:
            import pdfplumber
            with pdfplumber.open(str(filepath)) as pdf:
                return "\n---\n".join(p.extract_text() or "" for p in pdf.pages)
        except ImportError:
            logger.error("No PDF library available")
            return ""
    except Exception as e:
        logger.error(f"PDF extraction failed: {e}")
        return ""


def get_file_base64_for_vision(files: list[dict]) -> list[dict]:
    """
    Get files formatted for Claude vision API.
    Returns list of content blocks for the messages API.
    """
    blocks = []
    for f in files:
        filename = f.get("filename", "")
        content_b64 = f.get("content_base64", "")
        if not content_b64:
            continue

        if filename.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".webp")):
            ext = filename.rsplit(".", 1)[-1].lower()
            media_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
                         "gif": "image/gif", "webp": "image/webp"}
            blocks.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_map.get(ext, "image/png"),
                    "data": content_b64,
                },
            })
        elif filename.lower().endswith(".pdf"):
            blocks.append({
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": content_b64,
                },
            })

    return blocks