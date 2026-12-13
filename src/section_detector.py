"""Regex and heuristic-based resume section detector."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

SECTION_PATTERNS: Dict[str, List[str]] = {
    "summary": [
        r"professional\s+summary",
        r"executive\s+summary",
        r"career\s+summary",
        r"summary",
        r"profile",
        r"about\s+me",
        r"career\s+objective",
        r"objective",
    ],
    "education": [
        r"education(?:\s+and\s+qualifications)?",
        r"academic\s+background",
        r"academic\s+qualifications",
        r"academics",
        r"qualifications",
    ],
    "experience": [
        r"(?:work|professional|industry|relevant|internship)\s+experience",
        r"employment\s+history",
        r"work\s+history",
        r"career\s+history",
        r"experience",
        r"internships?",
    ],
    "projects": [
        r"(?:personal|academic|key|selected|notable|technical)\s+projects",
        r"projects?",
        r"portfolio",
    ],
    "skills": [
        r"(?:technical|core|key|programming|relevant)\s+skills",
        r"skills(?:\s*(?:&|and)\s*(?:tools|technologies|competencies))?",
        r"core\s+competencies",
        r"tech\s+stack",
        r"technologies",
        r"tools\s*(?:&|and)\s*technologies",
    ],
    "certifications": [
        r"certifications?(?:\s*(?:&|and)\s*(?:licenses|courses|training))?",
        r"licenses?(?:\s*(?:&|and)\s*certifications?)?",
        r"courses?(?:\s*(?:&|and)\s*certifications?)?",
        r"professional\s+development",
    ],
    "achievements": [
        r"achievements?",
        r"awards?(?:\s*(?:&|and)\s*honors?)?",
        r"honors?(?:\s*(?:&|and)\s*awards?)?",
        r"publications?",
        r"extracurricular\s+activities",
        r"activities",
    ],
}

CORE_SECTIONS = ("summary", "education", "experience", "projects", "skills", "certifications")


@dataclass
class DetectedSections:
    """Container for segmented resume sections."""

    header_text: str
    sections: Dict[str, str] = field(default_factory=dict)
    found_sections: List[str] = field(default_factory=list)
    missing_core_sections: List[str] = field(default_factory=list)


def _match_heading(line: str) -> str | None:
    """Return canonical section name if line looks like a section heading, else None."""
    cleaned = line.strip()
    if not cleaned:
        return None

    # Headings are short and do not look like full sentences ending in periods
    if len(cleaned) > 55 or cleaned.endswith("."):
        return None
    words = cleaned.rstrip(":").split()
    if len(words) > 6:
        return None

    candidate = re.sub(r"[:|\-_=]+$", "", cleaned).strip()
    candidate = re.sub(r"^[\-_=|]+\s*", "", candidate).strip()
    if not candidate:
        return None

    # Prefer lines that are uppercase, title-case, or explicitly end with ':'
    is_styled_heading = (
        cleaned.endswith(":")
        or candidate.isupper()
        or candidate.istitle()
        or len(words) <= 3
    )
    if not is_styled_heading:
        return None

    lowered = candidate.lower()
    for canonical, patterns in SECTION_PATTERNS.items():
        for pat in patterns:
            if re.fullmatch(pat, lowered):
                return canonical
    return None


def detect_sections(cleaned_text: str) -> DetectedSections:
    """Split cleaned resume text into canonical sections using regex and heuristics.

    Args:
        cleaned_text: Cleaned resume text.

    Returns:
        DetectedSections mapping section names to text bodies.
    """
    if not cleaned_text:
        return DetectedSections(
            header_text="",
            sections={},
            found_sections=[],
            missing_core_sections=list(CORE_SECTIONS),
        )

    header_lines: List[str] = []
    sections: Dict[str, List[str]] = {}
    current_section: str | None = None

    for line in cleaned_text.splitlines():
        matched = _match_heading(line)
        if matched is not None:
            current_section = matched
            sections.setdefault(current_section, [])
            continue

        if current_section is None:
            header_lines.append(line)
        else:
            sections[current_section].append(line)

    merged_sections = {
        sec: "\n".join(lines).strip()
        for sec, lines in sections.items()
        if "\n".join(lines).strip()
    }
    found = list(merged_sections.keys())
    missing = [sec for sec in CORE_SECTIONS if sec not in merged_sections]

    return DetectedSections(
        header_text="\n".join(header_lines).strip(),
        sections=merged_sections,
        found_sections=found,
        missing_core_sections=missing,
    )
