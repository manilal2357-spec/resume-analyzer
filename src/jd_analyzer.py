"""Job description parser and skill/experience requirement analyzer."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.skill_extractor import extract_skills

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_JOBS_PATH = DATA_DIR / "jobs.json"

PREFERRED_CUES = (
    "preferred",
    "nice to have",
    "nice-to-have",
    "bonus",
    "plus",
    "optional",
    "desired",
    "good to have",
    "advantageous",
)

EXP_RANGE_RE = re.compile(
    r"(\d+)\s*(?:-|–|to)\s*(\d+)\s*\+?\s*(?:years?|yrs?)", re.IGNORECASE
)
EXP_SINGLE_RE = re.compile(r"(\d+)\s*\+?\s*(?:years?|yrs?)", re.IGNORECASE)


@dataclass
class AnalyzedJD:
    """Structured representation of a target job role or custom job description."""

    title: str
    raw_text: str
    required_skills: List[str] = field(default_factory=list)
    preferred_skills: List[str] = field(default_factory=list)
    all_skills: List[str] = field(default_factory=list)
    skill_counts: Dict[str, int] = field(default_factory=dict)
    skill_categories: Dict[str, str] = field(default_factory=dict)
    skill_importance: Dict[str, float] = field(default_factory=dict)
    min_experience_years: float = 0.0
    target_experience_years: float = 1.0
    related_titles: List[str] = field(default_factory=list)
    unknown_terms: List[str] = field(default_factory=list)
    is_custom: bool = False


@lru_cache(maxsize=2)
def load_jobs_catalog(jobs_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load predefined job roles from data/jobs.json."""
    path = Path(jobs_path) if jobs_path else DEFAULT_JOBS_PATH
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("roles", [])


def _extract_jd_years(text: str) -> tuple[float, float]:
    """Extract minimum and target experience years from JD text."""
    m_range = EXP_RANGE_RE.search(text)
    if m_range:
        low = float(m_range.group(1))
        high = float(m_range.group(2))
        return low, max(low, high)

    m_single = EXP_SINGLE_RE.search(text)
    if m_single:
        yrs = float(m_single.group(1))
        return yrs, max(yrs, yrs + 1.0)

    lowered = text.lower()
    if any(k in lowered for k in ("entry level", "entry-level", "junior", "intern", "fresher", "new grad")):
        return 0.0, 1.0
    if any(k in lowered for k in ("senior", "staff", "principal", "lead")):
        return 3.0, 5.0
    return 0.0, 2.0


def _infer_title_from_text(jd_text: str) -> str:
    """Heuristically infer a job title from the first few lines of a custom JD."""
    for line in jd_text.splitlines():
        clean = line.strip(" -:*•")
        if not clean:
            continue
        if len(clean.split()) <= 8 and not clean.endswith("."):
            # Strip prefixes like "Job Title:" or "Role:"
            clean = re.sub(r"^(?:job\s*title|role|position)\s*:\s*", "", clean, flags=re.IGNORECASE)
            if clean:
                return clean
        break
    return "Custom Target Role"


def analyze_predefined_role(
    role: Dict[str, Any],
    skills_path: Optional[str] = None,
    nlp: Any = None,
) -> AnalyzedJD:
    """Convert a predefined role entry from jobs.json into an AnalyzedJD object."""
    description = role.get("description", "")
    req = list(dict.fromkeys(role.get("required_skills", [])))
    pref = [s for s in dict.fromkeys(role.get("preferred_skills", [])) if s not in req]

    extracted = extract_skills(description, skills_path=skills_path, nlp=nlp, include_unknown=False)
    # Build category lookup from full taxonomy extraction on joined skill names
    joined_skills = ", ".join(req + pref) + "\n" + description
    tax_info = extract_skills(joined_skills, skills_path=skills_path, nlp=None)

    skill_counts: Dict[str, int] = dict(extracted.skill_counts)
    for skill in req:
        skill_counts[skill] = max(skill_counts.get(skill, 0), 2)
    for skill in pref:
        skill_counts[skill] = max(skill_counts.get(skill, 0), 1)

    importance: Dict[str, float] = {}
    for skill in req:
        importance[skill] = round(2.0 + 0.35 * skill_counts.get(skill, 1), 2)
    for skill in pref:
        importance[skill] = round(1.0 + 0.25 * skill_counts.get(skill, 1), 2)

    all_skills = list(dict.fromkeys(req + pref))
    rich_text = (
        f"{role.get('title', '')}\n{description}\n"
        f"Required skills: {', '.join(req)}.\n"
        f"Preferred skills: {', '.join(pref)}."
    )

    return AnalyzedJD(
        title=role.get("title", "Target Role"),
        raw_text=rich_text,
        required_skills=req,
        preferred_skills=pref,
        all_skills=all_skills,
        skill_counts=skill_counts,
        skill_categories=tax_info.skill_categories,
        skill_importance=importance,
        min_experience_years=float(role.get("min_experience_years", 0)),
        target_experience_years=float(role.get("target_experience_years", 2)),
        related_titles=list(role.get("related_titles", [])),
        is_custom=False,
    )


def analyze_custom_jd(
    jd_text: str,
    title: Optional[str] = None,
    skills_path: Optional[str] = None,
    nlp: Any = None,
) -> AnalyzedJD:
    """Analyze a custom pasted job description, separating required vs preferred skills."""
    cleaned_jd = (jd_text or "").strip()
    if not cleaned_jd:
        raise ValueError("Job description is empty. Please paste a job description or pick a role.")

    required_chunks: List[str] = []
    preferred_chunks: List[str] = []
    in_preferred_block = False

    for line in cleaned_jd.splitlines():
        stripped = line.strip()
        lower = stripped.lower()
        if not stripped:
            continue

        # Detect transition into preferred/nice-to-have section or sentence
        if any(cue in lower for cue in PREFERRED_CUES):
            if len(stripped.split()) <= 8 or stripped.endswith(":"):
                in_preferred_block = True
            preferred_chunks.append(stripped)
            continue

        if any(k in lower for k in ("required", "must have", "minimum qualifications", "responsibilities")):
            if len(stripped.split()) <= 8 or stripped.endswith(":"):
                in_preferred_block = False

        if in_preferred_block:
            preferred_chunks.append(stripped)
        else:
            required_chunks.append(stripped)

    req_text = "\n".join(required_chunks)
    pref_text = "\n".join(preferred_chunks)

    full_extract = extract_skills(cleaned_jd, skills_path=skills_path, nlp=nlp, include_unknown=True)
    req_extract = extract_skills(req_text, skills_path=skills_path, nlp=None)
    pref_extract = extract_skills(pref_text, skills_path=skills_path, nlp=None)

    req_skills = list(req_extract.all_skills)
    pref_skills = [s for s in pref_extract.all_skills if s not in req_skills]

    # If the JD didn't separate sections cleanly and req_skills is empty, treat all as required
    if not req_skills and full_extract.all_skills:
        req_skills = list(full_extract.all_skills)
        pref_skills = []

    importance: Dict[str, float] = {}
    for s in req_skills:
        importance[s] = round(2.0 + 0.35 * full_extract.skill_counts.get(s, 1), 2)
    for s in pref_skills:
        importance[s] = round(1.0 + 0.25 * full_extract.skill_counts.get(s, 1), 2)

    min_yrs, target_yrs = _extract_jd_years(cleaned_jd)
    resolved_title = title.strip() if title and title.strip() else _infer_title_from_text(cleaned_jd)

    return AnalyzedJD(
        title=resolved_title,
        raw_text=cleaned_jd,
        required_skills=req_skills,
        preferred_skills=pref_skills,
        all_skills=list(dict.fromkeys(req_skills + pref_skills)),
        skill_counts=full_extract.skill_counts,
        skill_categories=full_extract.skill_categories,
        skill_importance=importance,
        min_experience_years=min_yrs,
        target_experience_years=target_yrs,
        related_titles=[],
        unknown_terms=full_extract.unknown_terms,
        is_custom=True,
    )
