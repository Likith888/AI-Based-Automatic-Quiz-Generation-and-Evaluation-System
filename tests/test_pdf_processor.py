"""Unit tests for PDF extraction and text preprocessing."""

from __future__ import annotations

import pymupdf
import pytest

from src.pdf_processor import (
    PDFProcessingError,
    extract_text_from_pdf,
    preprocess_text,
    process_study_material,
    validate_study_text,
)


def _build_pdf_bytes(pages: list[str]) -> bytes:
    """Create an in-memory PDF document using PyMuPDF for testing."""
    doc = pymupdf.open()
    for content in pages:
        page = doc.new_page()
        if content:
            page.insert_text((72, 72), content)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_extract_text_from_valid_pdf() -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "Page 1: Transformers use self-attention to process tokens in parallel.",
            "Page 2: Round Robin scheduling assigns a fixed time quantum to processes.",
        ]
    )
    raw_text, page_count = extract_text_from_pdf(pdf_bytes)
    assert page_count == 2
    assert "self-attention" in raw_text
    assert "Round Robin" in raw_text


def test_extract_text_rejects_empty_and_corrupted_pdf() -> None:
    with pytest.raises(PDFProcessingError, match="empty"):
        extract_text_from_pdf(b"")

    with pytest.raises(PDFProcessingError, match="corrupted|valid PDF"):
        extract_text_from_pdf(b"not-a-real-pdf-file")


def test_extract_text_rejects_blank_pdf() -> None:
    blank_pdf = _build_pdf_bytes([""])
    with pytest.raises(PDFProcessingError, match="No selectable text"):
        extract_text_from_pdf(blank_pdf)


def test_preprocess_text_cleans_noise_and_ligatures() -> None:
    noisy = "ﬁlter   extra   spaces\r\n\r\n\r\n\x00architec-\nture   • item one\u200b"
    cleaned, truncated = preprocess_text(noisy)
    assert not truncated
    assert "filter extra spaces" in cleaned
    assert "architecture" in cleaned
    assert "\x00" not in cleaned
    assert "\u200b" not in cleaned
    assert "\n\n\n" not in cleaned


def test_preprocess_text_truncates_cleanly() -> None:
    long_text = "Machine learning models generalize from data. " * 30
    cleaned, truncated = preprocess_text(long_text, max_chars=150)
    assert truncated is True
    assert len(cleaned) <= 150


def test_validate_study_text_enforces_minimums() -> None:
    with pytest.raises(PDFProcessingError, match="too short"):
        validate_study_text("Too short")

    with pytest.raises(PDFProcessingError, match="words"):
        validate_study_text("word " * 10 + "x" * 60)


def test_process_study_material_manual_and_pdf() -> None:
    sample = (
        "Operating systems manage CPU scheduling, virtual memory allocation, file systems, "
        "process synchronization, and deadlock prevention across concurrent user and kernel processes "
        "in modern computing systems."
    )
    manual_result = process_study_material(raw_text=sample, source_name="OS Notes")
    assert manual_result.source_type == "Manual Text"
    assert manual_result.word_count >= 20

    pdf_bytes = _build_pdf_bytes([sample])
    pdf_result = process_study_material(pdf_bytes=pdf_bytes, source_name="os.pdf")
    assert pdf_result.source_type == "PDF"
    assert pdf_result.page_count == 1
    assert "deadlock prevention" in pdf_result.cleaned_text
