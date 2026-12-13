"""Text cleaning and normalization utilities for resume and JD text."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import List

# Common decorative bullet characters found in PDF resumes
BULLET_CHARS_RE = re.compile(r"^[\s•●▪▫◦‣∙◉○◆◇■□➢➣➤\-–—*]+\s*")
INLINE_BULLET_RE = re.compile(r"[•●▪▫◦‣∙◉◆◇■□➢➣➤]")
PAGE_NUMBER_RE = re.compile(
    r"^\s*(?:page\s+\d+(?:\s*(?:of|/)\s*\d+)?|\d+\s*/\s*\d+)\s*$",
    re.IGNORECASE,
)
CONFIDENTIAL_FOOTER_RE = re.compile(
    r"^\s*(?:confidential|curriculum vitae|resume\s*[-|]\s*page\s*\d+)\s*$",
    re.IGNORECASE,
)

LIGATURE_MAP = {
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb00": "ff",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u2013": "-",
    "\u2014": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00a0": " ",
    "\u200b": "",
}


def _normalize_unicode(text: str) -> str:
    """Normalize ligatures, smart quotes, dashes, and invisible characters."""
    text = unicodedata.normalize("NFKC", text)
    for src, dst in LIGATURE_MAP.items():
        text = text.replace(src, dst)
    return text


def _remove_repeated_headers_footers(pages: List[str]) -> List[str]:
    """Remove identical header/footer lines repeated across multiple pages."""
    if len(pages) < 2:
        return pages

    top_lines: List[str] = []
    bottom_lines: List[str] = []
    split_pages = [
        [line.strip() for line in p.splitlines() if line.strip()] for p in pages
    ]

    for lines in split_pages:
        if lines:
            top_lines.append(lines[0])
            bottom_lines.append(lines[-1])

    top_counts = Counter(top_lines)
    bottom_counts = Counter(bottom_lines)
    repeated_headers = {line for line, cnt in top_counts.items() if cnt >= 2 and len(line) < 80}
    repeated_footers = {line for line, cnt in bottom_counts.items() if cnt >= 2 and len(line) < 80}

    cleaned_pages: List[str] = []
    for lines in split_pages:
        if lines and lines[0] in repeated_headers:
            lines = lines[1:]
        if lines and lines[-1] in repeated_footers:
            lines = lines[:-1]
        cleaned_pages.append("\n".join(lines))
    return cleaned_pages


def extract_bullet_lines(raw_text: str) -> List[str]:
    """Extract bulleted lines from raw PDF text before bullet glyphs are stripped."""
    normalized = _normalize_unicode(raw_text).replace("<<<PAGE_BREAK>>>", "\n")
    bullets: List[str] = []
    for line in normalized.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r"^(?:[•●▪▫◦‣∙◉○◆◇■□➢➣➤]|[-*]\s+)\s*\S+", stripped):
            clean_item = BULLET_CHARS_RE.sub("", stripped).strip()
            if len(clean_item.split()) >= 3:
                bullets.append(clean_item)
    return bullets


def clean_resume_text(raw_text: str) -> str:
    """Clean extracted PDF text by removing bullets, headers/footers, and extra whitespace.

    Args:
        raw_text: Raw text extracted by pdfplumber or PyPDF2.

    Returns:
        Normalized, readable text suitable for section detection and NLP.
    """
    if not raw_text:
        return ""

    text = _normalize_unicode(raw_text)
    pages = text.split("<<<PAGE_BREAK>>>")
    pages = _remove_repeated_headers_footers(pages)
    text = "\n".join(pages)

    cleaned_lines: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            cleaned_lines.append("")
            continue

        if PAGE_NUMBER_RE.match(line) or CONFIDENTIAL_FOOTER_RE.match(line):
            continue

        # Strip leading and inline decorative bullet characters
        line = BULLET_CHARS_RE.sub("", line)
        line = INLINE_BULLET_RE.sub(" ", line)
        # Collapse multiple spaces/tabs inside a line
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            cleaned_lines.append(line)

    # Collapse 3+ consecutive newlines down to 2
    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()
