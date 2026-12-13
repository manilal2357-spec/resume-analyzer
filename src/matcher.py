"""Resume-to-JD matching engine with weighted 0-100 scoring and category breakdown."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.experience_extractor import ExperienceProfile
from src.jd_analyzer import AnalyzedJD
from src.skill_extractor import SkillExtractionResult, load_skills_taxonomy

WEIGHT_SKILL = 0.40
WEIGHT_SEMANTIC = 0.30
WEIGHT_EXPERIENCE = 0.15
WEIGHT_TFIDF = 0.15


@dataclass
class MatchResult:
    """Detailed match analysis between a candidate resume and a target job description."""

    overall_score: float
    label: str
    skill_score: float
    semantic_score: float
    experience_score: float
    tfidf_score: float
    matched_required_skills: List[str] = field(default_factory=list)
    matched_preferred_skills: List[str] = field(default_factory=list)
    matched_skills: List[str] = field(default_factory=list)
    missing_required_skills: List[str] = field(default_factory=list)
    missing_preferred_skills: List[str] = field(default_factory=list)
    category_coverage: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    semantic_method: str = "sentence-transformers"


def score_to_label(score: float) -> str:
    """Map a 0-100 match score to Poor / Fair / Good / Excellent."""
    if score < 40.0:
        return "Poor"
    if score < 60.0:
        return "Fair"
    if score < 80.0:
        return "Good"
    return "Excellent"


def compute_skill_match_score(
    resume_skills: Sequence[str],
    required_skills: Sequence[str],
    preferred_skills: Sequence[str],
) -> tuple[float, List[str], List[str], List[str], List[str]]:
    """Compute weighted skill match (required = 1.0, preferred = 0.5).

    Returns:
        (score_0_to_1, matched_req, matched_pref, missing_req, missing_pref)
    """
    resume_set = {s.lower(): s for s in resume_skills}

    matched_req = [s for s in required_skills if s.lower() in resume_set]
    missing_req = [s for s in required_skills if s.lower() not in resume_set]

    matched_pref = [s for s in preferred_skills if s.lower() in resume_set]
    missing_pref = [s for s in preferred_skills if s.lower() not in resume_set]

    total_weight = len(required_skills) + 0.5 * len(preferred_skills)
    if total_weight <= 0:
        return 0.0, matched_req, matched_pref, missing_req, missing_pref

    matched_weight = len(matched_req) + 0.5 * len(matched_pref)
    score = max(0.0, min(1.0, matched_weight / total_weight))
    return score, matched_req, matched_pref, missing_req, missing_pref


def compute_tfidf_similarity(resume_text: str, jd_text: str) -> float:
    """Compute calibrated cosine similarity between resume and JD using TF-IDF (1-2 ngrams)."""
    if not resume_text.strip() or not jd_text.strip():
        return 0.0
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=5000,
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform([resume_text, jd_text])
        raw_sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
        # In a 2-doc resume/JD TF-IDF pair, strong matches sit at ~0.25-0.45 raw cosine
        calibrated = min(1.0, raw_sim / 0.38)
        return max(0.0, calibrated)
    except ValueError:
        return 0.0


def compute_semantic_similarity(
    resume_text: str,
    jd_text: str,
    embedder: Any = None,
    resume_embedding: Optional[np.ndarray] = None,
) -> tuple[float, str]:
    """Compute semantic similarity using sentence-transformer embeddings (with TF-IDF fallback)."""
    if not resume_text.strip() or not jd_text.strip():
        return 0.0, "empty"

    if embedder is not None:
        try:
            r_vec = (
                resume_embedding
                if resume_embedding is not None
                else embedder.encode([resume_text[:6000]], normalize_embeddings=True)[0]
            )
            j_vec = embedder.encode([jd_text[:6000]], normalize_embeddings=True)[0]
            raw_sim = float(np.dot(r_vec, j_vec))
            # Calibrate MiniLM cosine range (~0.15 unrelated to ~0.72 strong match) into [0, 1]
            calibrated = (raw_sim - 0.12) / 0.60
            return max(0.0, min(1.0, calibrated)), "all-MiniLM-L6-v2"
        except Exception:
            pass

    # Fallback if embedder isn't loaded (e.g., restricted environments or lightweight tests)
    return compute_tfidf_similarity(resume_text, jd_text), "tfidf-fallback"


def _token_jaccard(a: str, b: str) -> float:
    """Token overlap similarity for job title matching."""
    toks_a = {t for t in a.lower().split() if len(t) > 1}
    toks_b = {t for t in b.lower().split() if len(t) > 1}
    if not toks_a or not toks_b:
        return 0.0
    return len(toks_a & toks_b) / len(toks_a | toks_b)


def compute_experience_relevance(
    exp_profile: ExperienceProfile,
    jd: AnalyzedJD,
) -> float:
    """Compute experience relevance (0 to 1) from years of experience and job title similarity."""
    # 1. Years component (65% of experience subscore)
    candidate_years = exp_profile.total_years
    # Count meaningful technical projects as partial hands-on credit for students
    effective_years = candidate_years + min(0.5, exp_profile.project_count * 0.15)
    min_req = jd.min_experience_years
    target = max(1.0, jd.target_experience_years)

    if min_req <= 0:
        years_score = 1.0 if effective_years >= 0.3 else 0.75
    elif effective_years >= target:
        years_score = 1.0
    elif effective_years >= min_req:
        years_score = 0.8 + 0.2 * ((effective_years - min_req) / max(0.5, target - min_req))
    else:
        years_score = max(0.15, effective_years / max(1.0, min_req))

    # 2. Title relevance component (35% of experience subscore)
    candidate_titles = exp_profile.job_titles
    target_titles = [jd.title] + list(jd.related_titles)
    if not candidate_titles:
        title_score = 0.45 if exp_profile.project_count > 0 else 0.25
    else:
        best_sim = 0.0
        for ct in candidate_titles:
            for tt in target_titles:
                best_sim = max(best_sim, _token_jaccard(ct, tt))
        title_score = max(0.30, min(1.0, best_sim * 1.4))

    return max(0.0, min(1.0, 0.65 * years_score + 0.35 * title_score))


def compute_category_coverage(
    resume_skills: SkillExtractionResult,
    jd: AnalyzedJD,
    skills_path: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Compute skill coverage by taxonomy category for radar chart visualization."""
    taxonomy = load_skills_taxonomy(skills_path)
    categories = taxonomy.get("categories", [])
    resume_set = {s.lower() for s in resume_skills.all_skills}

    coverage: Dict[str, Dict[str, Any]] = {}
    for cat in categories:
        res_cat_skills = resume_skills.skills_by_category.get(cat, [])
        jd_cat_skills = [
            s for s in jd.all_skills if jd.skill_categories.get(s) == cat
        ]
        if not res_cat_skills and not jd_cat_skills:
            continue

        matched_in_cat = [s for s in jd_cat_skills if s.lower() in resume_set]
        jd_count = len(jd_cat_skills)
        res_count = len(res_cat_skills)
        matched_count = len(matched_in_cat)

        coverage_pct = (
            round(100.0 * matched_count / jd_count, 1)
            if jd_count > 0
            else (100.0 if res_count > 0 else 0.0)
        )
        jd_target_pct = 100.0 if jd_count > 0 else 0.0

        coverage[cat] = {
            "resume_count": res_count,
            "jd_count": jd_count,
            "matched_count": matched_count,
            "resume_coverage_pct": coverage_pct,
            "jd_requirement_pct": jd_target_pct,
            "matched_skills": matched_in_cat,
        }

    return coverage


def match_resume_to_jd(
    resume_text: str,
    resume_skills: SkillExtractionResult,
    exp_profile: ExperienceProfile,
    jd: AnalyzedJD,
    embedder: Any = None,
    resume_embedding: Optional[np.ndarray] = None,
    skills_path: Optional[str] = None,
) -> MatchResult:
    """Compute the full weighted Match Score (0-100) and skill gap breakdown."""
    (
        skill_score,
        matched_req,
        matched_pref,
        missing_req,
        missing_pref,
    ) = compute_skill_match_score(
        resume_skills.all_skills,
        jd.required_skills,
        jd.preferred_skills,
    )

    # Sort missing skills by JD importance descending
    missing_req_sorted = sorted(
        missing_req, key=lambda s: (-jd.skill_importance.get(s, 1.0), s.lower())
    )
    missing_pref_sorted = sorted(
        missing_pref, key=lambda s: (-jd.skill_importance.get(s, 0.5), s.lower())
    )

    semantic_score, sem_method = compute_semantic_similarity(
        resume_text, jd.raw_text, embedder=embedder, resume_embedding=resume_embedding
    )
    exp_score = compute_experience_relevance(exp_profile, jd)
    tfidf_score = compute_tfidf_similarity(resume_text, jd.raw_text)

    weighted_0_to_1 = (
        WEIGHT_SKILL * skill_score
        + WEIGHT_SEMANTIC * semantic_score
        + WEIGHT_EXPERIENCE * exp_score
        + WEIGHT_TFIDF * tfidf_score
    )
    overall = round(max(0.0, min(100.0, weighted_0_to_1 * 100.0)), 1)

    category_coverage = compute_category_coverage(
        resume_skills, jd, skills_path=skills_path
    )

    return MatchResult(
        overall_score=overall,
        label=score_to_label(overall),
        skill_score=round(skill_score * 100.0, 1),
        semantic_score=round(semantic_score * 100.0, 1),
        experience_score=round(exp_score * 100.0, 1),
        tfidf_score=round(tfidf_score * 100.0, 1),
        matched_required_skills=matched_req,
        matched_preferred_skills=matched_pref,
        matched_skills=list(dict.fromkeys(matched_req + matched_pref)),
        missing_required_skills=missing_req_sorted,
        missing_preferred_skills=missing_pref_sorted,
        category_coverage=category_coverage,
        semantic_method=sem_method,
    )
