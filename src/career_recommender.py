"""Career path recommender evaluating resume fit across all roles in jobs.json."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np

from src.experience_extractor import ExperienceProfile
from src.jd_analyzer import analyze_predefined_role, load_jobs_catalog
from src.matcher import MatchResult, match_resume_to_jd
from src.skill_extractor import SkillExtractionResult


@dataclass
class CareerRecommendation:
    """Recommended career path with match breakdown and fit rationale."""

    role_id: str
    title: str
    category: str
    match_score: float
    label: str
    skill_score: float
    semantic_score: float
    matched_skills: List[str] = field(default_factory=list)
    missing_required_skills: List[str] = field(default_factory=list)
    why_it_fits: str = ""


def _build_fit_explanation(
    title: str,
    match: MatchResult,
    exp_profile: ExperienceProfile,
    min_years: float,
) -> str:
    """Create a concise, grounded explanation for why a role fits the candidate."""
    top_matched = match.matched_skills[:5]
    skills_phrase = (
        f"You already demonstrate key skills including {', '.join(top_matched)}."
        if top_matched
        else "Your general background overlaps conceptually with this role."
    )

    if exp_profile.total_years >= min_years:
        exp_phrase = (
            f"Your {exp_profile.total_years:.1f} yrs experience meets the {min_years:.0f}+ yr expectation."
            if min_years > 0
            else "It is accessible at entry/student level."
        )
    else:
        exp_phrase = (
            f"With {exp_profile.project_count} project(s), targeted upskilling can bridge the "
            f"{min_years:.0f}+ yr requirement."
        )

    gap_phrase = (
        f"Top gaps to close: {', '.join(match.missing_required_skills[:3])}."
        if match.missing_required_skills
        else "You cover all required core skills for this role!"
    )
    return f"{skills_phrase} {exp_phrase} {gap_phrase}"


def recommend_careers(
    resume_text: str,
    resume_skills: SkillExtractionResult,
    exp_profile: ExperienceProfile,
    embedder: Any = None,
    jobs_path: Optional[str] = None,
    skills_path: Optional[str] = None,
    top_k: int = 5,
) -> List[CareerRecommendation]:
    """Score the resume against all roles in jobs.json and return the top K best fits."""
    roles = load_jobs_catalog(jobs_path)
    if not roles:
        return []

    resume_embedding: Optional[np.ndarray] = None
    if embedder is not None and resume_text.strip():
        try:
            resume_embedding = embedder.encode([resume_text[:6000]], normalize_embeddings=True)[0]
        except Exception:
            resume_embedding = None

    recommendations: List[CareerRecommendation] = []
    for role in roles:
        analyzed_jd = analyze_predefined_role(role, skills_path=skills_path, nlp=None)
        match = match_resume_to_jd(
            resume_text=resume_text,
            resume_skills=resume_skills,
            exp_profile=exp_profile,
            jd=analyzed_jd,
            embedder=embedder,
            resume_embedding=resume_embedding,
            skills_path=skills_path,
        )
        why = _build_fit_explanation(
            analyzed_jd.title,
            match,
            exp_profile,
            analyzed_jd.min_experience_years,
        )
        recommendations.append(
            CareerRecommendation(
                role_id=role.get("id", analyzed_jd.title.lower().replace(" ", "_")),
                title=analyzed_jd.title,
                category=role.get("category", "Technology"),
                match_score=match.overall_score,
                label=match.label,
                skill_score=match.skill_score,
                semantic_score=match.semantic_score,
                matched_skills=match.matched_skills,
                missing_required_skills=match.missing_required_skills,
                why_it_fits=why,
            )
        )

    recommendations.sort(key=lambda r: (-r.match_score, -r.skill_score, r.title))
    return recommendations[:top_k]
