"""PDF validation and text extraction using pdfplumber with PyPDF2 fallback."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import List

import pdfplumber
from PyPDF2 import PdfReader

MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
MIN_EXTRACTED_CHARS = 30


class PDFValidationError(ValueError):
    """Raised when an uploaded PDF fails validation or contains no readable text."""


@dataclass
class PDFExtractionResult:
    """Structured output from PDF text extraction."""

    text: str
    page_count: int
    method: str
    char_count: int
    has_tables: bool = False
    has_images: bool = False
    is_multi_column: bool = False
    warnings: List[str] = field(default_factory=list)


def validate_pdf_bytes(file_bytes: bytes, filename: str = "resume.pdf") -> None:
    """Validate uploaded PDF filename, size, non-emptiness, and PDF header.

    Raises:
        PDFValidationError: If any validation check fails.
    """
    if not filename.lower().endswith(".pdf"):
        raise PDFValidationError("Invalid file type. Please upload a PDF file (.pdf).")

    if not file_bytes or len(file_bytes) == 0:
        raise PDFValidationError("The uploaded PDF file is empty (0 bytes).")

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        size_mb = len(file_bytes) / (1024 * 1024)
        raise PDFValidationError(
            f"File size ({size_mb:.2f} MB) exceeds the 5 MB limit. Please upload a smaller PDF."
        )

    if not file_bytes[:1024].lstrip().startswith(b"%PDF-"):
        raise PDFValidationError(
            "The uploaded file does not appear to be a valid PDF document."
        )


def _detect_multi_column(page: pdfplumber.page.Page) -> tuple[bool, float]:
    """Heuristically detect if a page uses a two-column layout and return (is_multi, split_y)."""
    words = page.extract_words() or []
    if len(words) < 20 or not page.width:
        return False, 0.0

    mid_x = page.width * 0.5
    gutter_half = page.width * 0.015
    left_words = [w for w in words if w["x1"] < mid_x - gutter_half]
    right_words = [w for w in words if w["x0"] > mid_x + gutter_half]
    spanning_words = [
        w
        for w in words
        if w["x0"] <= mid_x - gutter_half and w["x1"] >= mid_x + gutter_half
    ]

    total = len(words)
    if (
        len(left_words) / total >= 0.25
        and len(right_words) / total >= 0.25
        and len(spanning_words) / total <= 0.15
    ):
        left_y = {(round(w["top"] / 15)) for w in left_words}
        right_y = {(round(w["top"] / 15)) for w in right_words}
        spanning_y = {(round(w["top"] / 15)) for w in spanning_words}
        overlap_buckets = (left_y & right_y) - spanning_y
        if len(overlap_buckets) >= 4:
            # Find the top Y where side-by-side columns start (below any full-width header)
            min_overlap_bucket = min(overlap_buckets)
            col_words = [
                w for w in (left_words + right_words)
                if round(w["top"] / 15) >= min_overlap_bucket
            ]
            split_y = max(0.0, min(w["top"] for w in col_words) - 3.0) if col_words else 0.0
            return True, split_y
    return False, 0.0


def _extract_page_text_pdfplumber(page: pdfplumber.page.Page) -> tuple[str, bool]:
    """Extract text from a single page, handling two-column layouts cleanly."""
    is_multi, split_y = _detect_multi_column(page)
    if is_multi:
        mid_x = page.width * 0.5
        parts: List[str] = []
        if split_y > 10.0:
            header_crop = page.crop((0, 0, page.width, split_y))
            header_text = header_crop.extract_text(x_tolerance=2, y_tolerance=3) or ""
            if header_text.strip():
                parts.append(header_text.strip())

        left_crop = page.crop((0, split_y, mid_x, page.height))
        right_crop = page.crop((mid_x, split_y, page.width, page.height))
        left_text = left_crop.extract_text(x_tolerance=2, y_tolerance=3) or ""
        right_text = right_crop.extract_text(x_tolerance=2, y_tolerance=3) or ""
        for p in (left_text.strip(), right_text.strip()):
            if p:
                parts.append(p)
        return "\n".join(parts), True

    text = page.extract_text(x_tolerance=2, y_tolerance=3) or ""
    return text, False


def _extract_with_pdfplumber(file_bytes: bytes) -> PDFExtractionResult:
    """Primary extraction path using pdfplumber."""
    pages_text: List[str] = []
    has_tables = False
    has_images = False
    is_multi_column = False

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        page_count = len(pdf.pages)
        for page in pdf.pages:
            try:
                if page.find_tables():
                    has_tables = True
            except Exception:
                pass
            if getattr(page, "images", None):
                if len(page.images) > 0:
                    has_images = True

            page_text, multi = _extract_page_text_pdfplumber(page)
            if multi:
                is_multi_column = True
            if page_text.strip():
                pages_text.append(page_text.strip())

    full_text = "\n\n<<<PAGE_BREAK>>>\n\n".join(pages_text)
    return PDFExtractionResult(
        text=full_text,
        page_count=page_count,
        method="pdfplumber",
        char_count=len(full_text.strip()),
        has_tables=has_tables,
        has_images=has_images,
        is_multi_column=is_multi_column,
    )


def _extract_with_pypdf2(file_bytes: bytes) -> PDFExtractionResult:
    """Fallback extraction path using PyPDF2."""
    reader = PdfReader(io.BytesIO(file_bytes))
    pages_text: List[str] = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages_text.append(page_text.strip())

    full_text = "\n\n<<<PAGE_BREAK>>>\n\n".join(pages_text)
    return PDFExtractionResult(
        text=full_text,
        page_count=len(reader.pages),
        method="PyPDF2",
        char_count=len(full_text.strip()),
    )


def extract_text_from_pdf(
    file_bytes: bytes, filename: str = "resume.pdf"
) -> PDFExtractionResult:
    """Validate and extract text from a resume PDF using pdfplumber with PyPDF2 fallback.

    Args:
        file_bytes: Raw bytes of the uploaded PDF.
        filename: Original filename for extension validation.

    Returns:
        PDFExtractionResult containing extracted text and PDF metadata.

    Raises:
        PDFValidationError: If validation fails or no selectable text is found.
    """
    validate_pdf_bytes(file_bytes, filename)

    warnings: List[str] = []
    result: PDFExtractionResult | None = None

    try:
        result = _extract_with_pdfplumber(file_bytes)
    except Exception as exc:
        warnings.append(f"Primary parser (pdfplumber) failed ({exc}); used PyPDF2 fallback.")

    if result is None or len(result.text.replace("<<<PAGE_BREAK>>>", "").strip()) < MIN_EXTRACTED_CHARS:
        try:
            fallback = _extract_with_pypdf2(file_bytes)
            if result is None or fallback.char_count > result.char_count:
                fallback.warnings.extend(warnings)
                if result is not None:
                    fallback.has_tables = result.has_tables
                    fallback.has_images = result.has_images
                    fallback.warnings.append(
                        "Primary parser extracted minimal text; switched to PyPDF2 fallback."
                    )
                result = fallback
        except Exception as exc:
            if result is None:
                raise PDFValidationError(
                    f"Could not read the PDF file ({exc}). It may be corrupted or encrypted."
                ) from exc

    plain_chars = len(result.text.replace("<<<PAGE_BREAK>>>", "").strip())
    if plain_chars < MIN_EXTRACTED_CHARS:
        raise PDFValidationError(
            "No readable text could be extracted from this PDF. It appears to be a "
            "scanned image-only PDF or empty document. Please upload a text-based PDF "
            "(exported from Word, Google Docs, or LaTeX)."
        )

    result.warnings.extend(warnings)
    result.char_count = plain_chars
    return result
