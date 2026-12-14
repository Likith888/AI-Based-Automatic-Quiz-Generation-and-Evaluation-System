"""PDF text extraction using PyMuPDF and study-material text preprocessing."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import pymupdf

from src.config import MAX_CONTEXT_CHARS, MAX_PDF_SIZE_MB, MIN_TEXT_LENGTH, MIN_WORD_COUNT


class PDFProcessingError(Exception):
    """Raised when PDF extraction or text preprocessing fails validation."""


@dataclass(frozen=True)
class ExtractionResult:
    """Structured result containing raw/cleaned study text and metadata."""

    source_name: str
    source_type: str  # "PDF" or "Manual Text" or "Sample Material"
    raw_text: str
    cleaned_text: str
    page_count: int
    char_count_raw: int
    char_count_cleaned: int
    word_count: int
    truncated: bool


_LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00a0": " ",  # Non-breaking space
        "\u200b": "",   # Zero-width space
        "\u200c": "",   # Zero-width non-joiner
        "\u200d": "",   # Zero-width joiner
        "\ufeff": "",   # Byte order mark
    }
)


def extract_text_from_pdf(
    file_bytes: bytes,
    max_size_mb: int = MAX_PDF_SIZE_MB,
) -> tuple[str, int]:
    """Extract plain text from PDF bytes using PyMuPDF.

    Args:
        file_bytes: Raw binary contents of the uploaded PDF.
        max_size_mb: Maximum allowed file size in megabytes.

    Returns:
        Tuple of (extracted_raw_text, page_count).

    Raises:
        PDFProcessingError: If the file is empty, oversized, encrypted, corrupted,
            or contains no extractable text.
    """
    if not file_bytes:
        raise PDFProcessingError("The uploaded PDF file is empty.")

    max_bytes = max_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise PDFProcessingError(
            f"PDF size exceeds the {max_size_mb} MB limit. Please upload a smaller file."
        )

    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as document:
            if document.is_encrypted:
                raise PDFProcessingError(
                    "This PDF is password-protected. Please upload an unlocked PDF."
                )

            page_count = len(document)
            if page_count == 0:
                raise PDFProcessingError("The PDF contains zero pages.")

            pages_text: list[str] = []
            for page in document:
                page_text = page.get_text("text")
                if page_text and page_text.strip():
                    pages_text.append(page_text)
    except PDFProcessingError:
        raise
    except Exception as exc:
        raise PDFProcessingError(
            "Unable to read the PDF file. It may be corrupted or not a valid PDF."
        ) from exc

    combined_text = "\n\n".join(pages_text).strip()
    if not combined_text:
        raise PDFProcessingError(
            "No selectable text was found in this PDF. Scanned image-only PDFs "
            "require OCR before text extraction, or you can paste the text manually."
        )

    return combined_text, page_count


def preprocess_text(
    text: str,
    max_chars: int = MAX_CONTEXT_CHARS,
) -> tuple[str, bool]:
    """Clean and normalize study text by removing noise and redundant whitespace.

    Args:
        text: Raw extracted or manually entered text.
        max_chars: Maximum character budget sent to the LLM.

    Returns:
        Tuple of (cleaned_text, was_truncated).
    """
    if not isinstance(text, str):
        raise PDFProcessingError("Study material must be valid text.")

    # Normalize Unicode compatibility forms and replace PDF ligatures/BOMs
    cleaned = unicodedata.normalize("NFKC", text).translate(_LIGATURE_MAP)

    # Normalize CRLF / CR line endings to LF
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    # Remove non-printable control characters while preserving tabs and newlines
    cleaned = "".join(
        ch for ch in cleaned if ch in ("\n", "\t") or unicodedata.category(ch)[0] != "C"
    )

    # Rejoin words hyphenated across PDF line breaks (e.g., "architec-\nture")
    cleaned = re.sub(r"([A-Za-z0-9])-\s*\n\s*([A-Za-z0-9])", r"\1\2", cleaned)

    # Replace common bullet symbols with clean ASCII hyphen list markers
    cleaned = re.sub(r"[•▪◦●■◆▶►]+", " - ", cleaned)

    # Collapse repeated horizontal whitespace (spaces/tabs) on each line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)

    # Collapse 3+ consecutive newlines into a single paragraph break
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    was_truncated = False
    if len(cleaned) > max_chars:
        was_truncated = True
        snippet = cleaned[:max_chars]
        # Prefer cutting cleanly at the nearest sentence or whitespace boundary
        sentence_cut = max(snippet.rfind(". "), snippet.rfind(".\n"))
        if sentence_cut > int(max_chars * 0.7):
            cleaned = snippet[: sentence_cut + 1].strip()
        else:
            word_cut = snippet.rfind(" ")
            cleaned = (snippet[:word_cut] if word_cut > 0 else snippet).strip()

    return cleaned, was_truncated


def validate_study_text(cleaned_text: str) -> int:
    """Validate that preprocessed text has enough content for quiz generation.

    Returns:
        Word count of the validated text.

    Raises:
        PDFProcessingError: If text is too short or lacks sufficient words.
    """
    if not cleaned_text or len(cleaned_text) < MIN_TEXT_LENGTH:
        raise PDFProcessingError(
            f"Study material is too short ({len(cleaned_text)} characters). "
            f"Please provide at least {MIN_TEXT_LENGTH} characters of meaningful content."
        )

    words = re.findall(r"\b\w+\b", cleaned_text)
    word_count = len(words)
    if word_count < MIN_WORD_COUNT:
        raise PDFProcessingError(
            f"Study material contains only {word_count} words. Please provide at least "
            f"{MIN_WORD_COUNT} words so the LLM can generate reliable questions."
        )
    return word_count


def process_study_material(
    raw_text: str | None = None,
    pdf_bytes: bytes | None = None,
    source_name: str = "Study Material",
    source_type: str = "Manual Text",
    max_chars: int = MAX_CONTEXT_CHARS,
) -> ExtractionResult:
    """Extract (if PDF), preprocess, and validate study material into ExtractionResult."""
    if pdf_bytes is not None:
        extracted_text, page_count = extract_text_from_pdf(pdf_bytes)
        effective_type = "PDF"
    elif raw_text is not None:
        extracted_text = raw_text
        page_count = 1
        effective_type = source_type
    else:
        raise PDFProcessingError("Please upload a PDF document or enter study text.")

    cleaned_text, truncated = preprocess_text(extracted_text, max_chars=max_chars)
    word_count = validate_study_text(cleaned_text)

    return ExtractionResult(
        source_name=source_name or effective_type,
        source_type=effective_type,
        raw_text=extracted_text,
        cleaned_text=cleaned_text,
        page_count=page_count,
        char_count_raw=len(extracted_text),
        char_count_cleaned=len(cleaned_text),
        word_count=word_count,
        truncated=truncated,
    )
