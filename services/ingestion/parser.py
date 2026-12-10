import hashlib
import io
import re
import uuid
from typing import Any, Dict, List
import fitz  # PyMuPDF
import pytesseract
import tiktoken
from PIL import Image

from common.text_utils import clean_text

ENCODING = tiktoken.get_encoding("cl100k_base")


def detect_section(page_text: str, current_section: str) -> str:
    """Heuristically detect a section heading near the top of a page."""
    for raw_line in page_text.splitlines()[:12]:
        line = raw_line.strip()
        if 4 <= len(line) <= 80:
            if line.isupper() or re.match(r"^(Section|Article|Part|\d+\.)\s+", line, re.IGNORECASE):
                return clean_text(line)
    return current_section


def chunk_tokens(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    tokens = ENCODING.encode(text)
    if not tokens:
        return []
    step = max(1, chunk_size - chunk_overlap)
    chunks: List[str] = []
    for start in range(0, len(tokens), step):
        window = tokens[start : start + chunk_size]
        decoded = clean_text(ENCODING.decode(window))
        if decoded:
            chunks.append(decoded)
        if start + chunk_size >= len(tokens):
            break
    return chunks


def parse_and_chunk_pdf(
    pdf_bytes: bytes,
    document_id: str,
    chunk_size: int = 512,
    chunk_overlap: int = 51,
) -> List[Dict[str, Any]]:
    if not pdf_bytes:
        raise ValueError("Uploaded file is empty.")

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted PDF: {exc}") from exc

    if doc.page_count == 0:
        raise ValueError("PDF contains zero pages.")

    records: List[Dict[str, Any]] = []
    current_section = "General"

    for page_idx in range(doc.page_count):
        page_num = page_idx + 1
        raw_text = doc[page_idx].get_text("text") or ""

        # OCR fallback for scanned image-only PDF pages
        if not clean_text(raw_text):
            pix = doc[page_idx].get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            raw_text = pytesseract.image_to_string(img) or ""

        current_section = detect_section(raw_text, current_section)
        cleaned_page = clean_text(raw_text)
        if not cleaned_page:
            continue

        for chunk_idx, chunk_text in enumerate(chunk_tokens(cleaned_page, chunk_size, chunk_overlap)):
            chunk_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_DNS,
                    f"{document_id}:{page_num}:{chunk_idx}:{chunk_hash}",
                )
            )
            records.append(
                {
                    "point_id": point_id,
                    "text": chunk_text,
                    "document_id": document_id,
                    "source_file": document_id,
                    "page": page_num,
                    "section": current_section,
                    "chunk_index": chunk_idx,
                    "chunk_hash": chunk_hash,
                }
            )

    doc.close()
    if not records:
        raise ValueError("No readable text extracted from PDF.")
    return records