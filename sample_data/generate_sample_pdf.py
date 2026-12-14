"""Helper script to generate a sample PDF from sample_study_material.txt using PyMuPDF."""

from __future__ import annotations

from pathlib import Path

import pymupdf


def create_sample_pdf() -> Path:
    """Create sample_study_material.pdf inside sample_data/."""
    sample_dir = Path(__file__).resolve().parent
    txt_path = sample_dir / "sample_study_material.txt"
    pdf_path = sample_dir / "sample_study_material.pdf"

    content = txt_path.read_text(encoding="utf-8")

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)  # A4 size
    rect = pymupdf.Rect(50, 50, 545, 792)

    # Insert text cleanly; add overflow pages if needed
    remaining = content
    while remaining:
        rc = page.insert_textbox(
            rect,
            remaining,
            fontsize=11,
            fontname="helv",
            align=pymupdf.TEXT_ALIGN_LEFT,
        )
        if rc >= 0:
            break
        # Split roughly in half if a single page overflows
        split_idx = len(remaining) // 2
        break_pos = remaining.rfind("\n", 0, split_idx)
        cut = break_pos if break_pos > 0 else split_idx
        page = doc.new_page(width=595, height=842)
        remaining = remaining[cut:].lstrip()

    doc.save(pdf_path)
    doc.close()
    return pdf_path


if __name__ == "__main__":
    output_path = create_sample_pdf()
    print(f"Generated sample PDF at: {output_path}")
