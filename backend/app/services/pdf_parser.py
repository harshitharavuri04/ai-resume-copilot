import re
import io

import pdfplumber
import fitz  # PyMuPDF


def _extract_with_pdfplumber(file_bytes: bytes) -> str:
    text_parts = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def _extract_with_pymupdf(file_bytes: bytes) -> str:
    text_parts = []
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    for page in doc:
        text_parts.append(page.get_text("text"))
    return "\n".join(text_parts)


def extract_text(file_bytes: bytes) -> str:
    """
    Try pdfplumber first (handles most layouts well). If it returns
    suspiciously little text (< 100 chars), the PDF is likely using a
    layout pdfplumber struggles with -- fall back to PyMuPDF.
    """
    text = _extract_with_pdfplumber(file_bytes)

    if len(text.strip()) < 100:
        text = _extract_with_pymupdf(file_bytes)

    return clean_text(text)


def clean_text(raw: str) -> str:
    """Strip unicode bullets, normalize whitespace, fix common PDF artifacts."""
    if not raw:
        return ""

    # Common bullet / artifact characters found in exported resumes
    bullets = ["\u2022", "\u25e6", "\u25aa", "\u2023", "\uf0b7"]
    for b in bullets:
        raw = raw.replace(b, "-")

    # Collapse repeated whitespace/newlines
    raw = re.sub(r"[ \t]+", " ", raw)
    raw = re.sub(r"\n{3,}", "\n\n", raw)

    return raw.strip()
