"""Taxonomy-based skill extraction with alias, case, and plural handling."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_SKILLS_PATH = DATA_DIR / "skills.json"

# Short/ambiguous skill tokens requiring strict context-aware matching
CASE_SENSITIVE_BOUNDARY_SKILLS = {"C", "R", "Go"}

# Common non-skill uppercase acronyms to exclude from unknown-skill detection
ACRONYM_STOPLIST = {
    "US", "USA", "UK", "EU", "NYC", "SF", "LA", "HR", "PR", "PM", "CEO", "CTO",
    "VP", "GPA", "CGPA", "BS", "BA", "MS", "MA", "MBA", "PHD", "BTECH", "MTECH",
    "BE", "ME", "SSC", "HSC", "PDF", "CV", "JD", "ATS", "FAQ", "DIY", "ASAP",
    "ETC", "IE", "EG", "AM", "PM", "EST", "PST", "UTC", "IST", "FY", "Q1", "Q2",
    "Q3", "Q4", "KPI", "ROI", "OKR", "B2B", "B2C", "SAAS", "MON", "TUE", "WED",
    "THU", "FRI", "SAT", "SUN", "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL",
    "AUG", "SEP", "SEPT", "OCT", "NOV", "DEC",
}


@dataclass
class SkillExtractionResult:
    """Extracted skills grouped by taxonomy category along with mention counts."""

    all_skills: List[str] = field(default_factory=list)
    skills_by_category: Dict[str, List[str]] = field(default_factory=dict)
    skill_counts: Dict[str, int] = field(default_factory=dict)
    skill_categories: Dict[str, str] = field(default_factory=dict)
    unknown_terms: List[str] = field(default_factory=list)


@lru_cache(maxsize=2)
def load_skills_taxonomy(skills_path: Optional[str] = None) -> Dict[str, Any]:
    """Load and cache the curated skills taxonomy JSON."""
    path = Path(skills_path) if skills_path else DEFAULT_SKILLS_PATH
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _generate_surface_variants(term: str) -> Set[str]:
    """Generate singular/plural and punctuation variants for a skill term."""
    variants = {term}
    lower = term.lower()

    # Handle plural/singular variations for multi-character alphabetic endings
    if len(lower) >= 4 and re.search(r"[a-z]{3,}$", lower):
        if lower.endswith("s") and not lower.endswith(("ss", "us", "is", "js", "ts", "css")):
            variants.add(term[:-1])
        elif not lower.endswith(("s", "x", "z", "ch", "sh")):
            variants.add(f"{term}s")

    # Dot/space normalization for frameworks like React.js / ReactJS / React JS
    if ".js" in lower:
        base = re.sub(r"\.js$", "", term, flags=re.IGNORECASE)
        variants.add(f"{base}js")
        variants.add(f"{base} js")
    return variants


def _compile_term_pattern(term: str, case_sensitive: bool = False) -> re.Pattern[str]:
    """Compile a boundary-safe regex for a skill surface form."""
    escaped = re.escape(term)
    # Allow flexible whitespace/hyphens between multi-word terms
    escaped = escaped.replace(r"\ ", r"[\s\-]+")
    flags = 0 if case_sensitive else re.IGNORECASE

    # Prevent matching 'C' inside 'C++', 'C#', 'Objective-C', or 'USB-C'
    if term == "C":
        return re.compile(r"(?<![A-Za-z0-9_+\-#/\.])C(?![A-Za-z0-9_+\-#\.])")
    if term == "R":
        return re.compile(r"(?<![A-Za-z0-9_+\-#/\.])R(?![A-Za-z0-9_+\-#\.])")
    if term == "Go":
        # Match capitalized 'Go' in tech context or list separators, avoiding lowercase 'go'
        return re.compile(r"(?<![A-Za-z0-9_+\-])Go(?![A-Za-z0-9_+\-])")

    pattern = rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])"
    return re.compile(pattern, flags)


@lru_cache(maxsize=2)
def _build_compiled_matcher(
    skills_path: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, str], List[str]]:
    """Build compiled regex patterns for every skill and its aliases."""
    taxonomy = load_skills_taxonomy(skills_path)
    categories: List[str] = taxonomy.get("categories", [])
    entries: List[Dict[str, Any]] = []
    skill_to_cat: Dict[str, str] = {}

    for item in taxonomy.get("skills", []):
        canonical = item["name"]
        category = item["category"]
        skill_to_cat[canonical] = category

        raw_terms = [canonical] + list(item.get("aliases", []))
        patterns: List[re.Pattern[str]] = []
        seen_terms: Set[str] = set()

        for raw_term in raw_terms:
            if raw_term in CASE_SENSITIVE_BOUNDARY_SKILLS:
                if raw_term not in seen_terms:
                    seen_terms.add(raw_term)
                    patterns.append(_compile_term_pattern(raw_term, case_sensitive=True))
                continue

            for variant in _generate_surface_variants(raw_term):
                key = variant.lower()
                if key not in seen_terms:
                    seen_terms.add(key)
                    patterns.append(_compile_term_pattern(variant, case_sensitive=False))

        entries.append(
            {
                "name": canonical,
                "category": category,
                "patterns": patterns,
            }
        )

    return entries, skill_to_cat, categories


def _extract_unknown_tech_terms(
    text: str, matched_skills: Set[str], nlp: Any = None
) -> List[str]:
    """Identify potential technical skills/acronyms not present in the taxonomy."""
    if not text:
        return []

    matched_lower = {s.lower() for s in matched_skills}
    candidates: List[str] = []
    seen: Set[str] = set()

    # Check uppercase acronyms (2-7 chars) or CamelCase/dot-tech tokens
    token_pattern = re.compile(
        r"\b(?:[A-Z]{2,7}|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z]+\.(?:io|js|py))\b"
    )
    for match in token_pattern.finditer(text):
        tok = match.group(0).strip()
        if tok.upper() in ACRONYM_STOPLIST or tok.lower() in matched_lower:
            continue
        if tok.lower() not in seen and len(tok) >= 2:
            seen.add(tok.lower())
            candidates.append(tok)

    if nlp is not None:
        try:
            doc = nlp(text[:12000])
            for ent in doc.ents:
                if ent.label_ in {"PRODUCT", "ORG"}:
                    val = ent.text.strip()
                    if (
                        2 <= len(val) <= 30
                        and val.lower() not in matched_lower
                        and val.upper() not in ACRONYM_STOPLIST
                        and val.lower() not in seen
                        and not any(ch.isdigit() for ch in val[:2])
                    ):
                        seen.add(val.lower())
                        candidates.append(val)
        except Exception:
            pass

    return candidates[:15]


def extract_skills(
    text: str,
    skills_path: Optional[str] = None,
    nlp: Any = None,
    include_unknown: bool = False,
) -> SkillExtractionResult:
    """Extract canonical skills from text using the curated skills taxonomy.

    Handles aliases (e.g., 'JS' -> 'JavaScript', 'ML' -> 'Machine Learning'),
    case variations, and singular/plural variants.

    Args:
        text: Input resume or job description text.
        skills_path: Optional override path to skills.json.
        nlp: Optional loaded spaCy Language model for unknown-term extraction.
        include_unknown: Whether to surface candidate unknown technical terms.

    Returns:
        SkillExtractionResult with matched skills, categories, and frequencies.
    """
    if not text or not text.strip():
        return SkillExtractionResult()

    entries, skill_to_cat, category_order = _build_compiled_matcher(skills_path)
    skill_counts: Dict[str, int] = {}
    cat_map: Dict[str, List[str]] = defaultdict(list)

    for entry in entries:
        canonical = entry["name"]
        category = entry["category"]
        spans: List[Tuple[int, int]] = []

        for pattern in entry["patterns"]:
            for m in pattern.finditer(text):
                spans.append((m.start(), m.end()))

        if spans:
            # Deduplicate overlapping pattern matches at the same text position
            spans.sort()
            dedup_count = 0
            last_end = -1
            for start, end in spans:
                if start >= last_end:
                    dedup_count += 1
                    last_end = end
            if dedup_count > 0:
                skill_counts[canonical] = dedup_count
                cat_map[category].append(canonical)

    # Sort categories in canonical order and skills alphabetically within each category
    ordered_by_cat: Dict[str, List[str]] = {}
    for cat in category_order:
        if cat in cat_map:
            ordered_by_cat[cat] = sorted(cat_map[cat], key=str.lower)
    for cat, skills in cat_map.items():
        if cat not in ordered_by_cat:
            ordered_by_cat[cat] = sorted(skills, key=str.lower)

    all_skills = sorted(skill_counts.keys(), key=lambda s: (-skill_counts[s], s.lower()))
    matched_set = set(all_skills)
    unknown = (
        _extract_unknown_tech_terms(text, matched_set, nlp=nlp)
        if include_unknown
        else []
    )

    return SkillExtractionResult(
        all_skills=all_skills,
        skills_by_category=ordered_by_cat,
        skill_counts=skill_counts,
        skill_categories={s: skill_to_cat[s] for s in all_skills},
        unknown_terms=unknown,
    )
