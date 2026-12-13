"""Skill improvement roadmap and rule-based + optional Gemini suggestion engine."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from src.jd_analyzer import AnalyzedJD
from src.matcher import MatchResult
from src.resume_scorer import ResumeQualityResult

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_RESOURCES_PATH = DATA_DIR / "learning_resources.json"


@dataclass
class LearningRoadmapStep:
    """Single prioritized skill improvement step."""

    step_order: int
    skill: str
    priority: str  # "Required" or "Preferred"
    category: str
    resource_type: str
    estimated_time: str
    difficulty: str
    recommended_resource: str
    action_plan: str


@dataclass
class ImprovementSuggestions:
    """Combined skill roadmap and resume improvement recommendations."""

    roadmap: List[LearningRoadmapStep] = field(default_factory=list)
    rule_based_tips: List[str] = field(default_factory=list)
    bullet_rewrites: List[Dict[str, str]] = field(default_factory=list)
    ai_suggestions: Optional[str] = None
    ai_provider: str = "Offline Rule-Based Engine"


@lru_cache(maxsize=2)
def load_learning_resources(resources_path: Optional[str] = None) -> Dict[str, Any]:
    """Load learning resources mapping from JSON."""
    path = Path(resources_path) if resources_path else DEFAULT_RESOURCES_PATH
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_skill_roadmap(
    match_result: MatchResult,
    jd: AnalyzedJD,
    resources_path: Optional[str] = None,
    max_items: int = 8,
) -> List[LearningRoadmapStep]:
    """Create an ordered learning plan for top missing required and preferred skills."""
    res_data = load_learning_resources(resources_path)
    specific_map: Dict[str, Dict[str, str]] = res_data.get("resources", {})
    cat_defaults: Dict[str, Dict[str, str]] = res_data.get("category_defaults", {})

    prioritized: List[tuple[str, str]] = []
    for skill in match_result.missing_required_skills:
        prioritized.append((skill, "Required"))
    for skill in match_result.missing_preferred_skills:
        prioritized.append((skill, "Preferred"))

    roadmap: List[LearningRoadmapStep] = []
    for idx, (skill, priority) in enumerate(prioritized[:max_items], start=1):
        category = jd.skill_categories.get(skill, "Tools & Platforms")
        info = specific_map.get(skill) or cat_defaults.get(
            category,
            {
                "resource_type": "Hands-on Project + Documentation",
                "estimated_time": "1-2 weeks",
                "difficulty": "Intermediate",
                "title": f"Practical {skill} Mastery",
                "action_plan": f"Study {skill} fundamentals and ship a focused mini-project.",
            },
        )
        roadmap.append(
            LearningRoadmapStep(
                step_order=idx,
                skill=skill,
                priority=priority,
                category=category,
                resource_type=info.get("resource_type", "Course + Project"),
                estimated_time=info.get("estimated_time", "2 weeks"),
                difficulty=info.get("difficulty", "Intermediate"),
                recommended_resource=info.get("title", f"Practical {skill} Project"),
                action_plan=info.get("action_plan", f"Build a project demonstrating {skill}."),
            )
        )

    return roadmap


def _generate_rule_based_tips(
    quality: ResumeQualityResult,
    match_result: MatchResult,
    jd: AnalyzedJD,
) -> tuple[List[str], List[Dict[str, str]]]:
    """Generate actionable, deterministic resume improvements offline."""
    tips: List[str] = []

    if quality.missing_sections:
        pretty = ", ".join(s.title() for s in quality.missing_sections)
        tips.append(
            f"**Add Missing Sections ({pretty})**: Recruiters and ATS parsers expect standard headings. "
            "Include a 2-3 line Summary tailored to the target role and a dedicated Projects section if work experience is limited."
        )

    if quality.total_bullets_checked > 0:
        metric_pct = round(100 * quality.bullets_with_metrics / quality.total_bullets_checked)
        if metric_pct < 50:
            tips.append(
                f"**Quantify Your Impact ({metric_pct}% of bullets have metrics)**: Add concrete numbers "
                "(e.g., latency reduced by 35%, accuracy improved from 78% to 91%, served 1,200+ users, automated 6 hrs/week)."
            )
        verb_pct = round(100 * quality.bullets_with_action_verbs / quality.total_bullets_checked)
        if verb_pct < 70:
            tips.append(
                f"**Lead Bullets with Action Verbs ({verb_pct}% start strongly)**: Replace passive phrasing "
                "('Responsible for', 'Worked on') with impact verbs like *Engineered, Deployed, Automated, Reduced, Designed*."
            )

    for issue in quality.formatting_issues:
        tips.append(f"**Formatting & Length**: {issue}")

    for check in quality.ats_checks:
        if check.status in {"warn", "fail"}:
            tips.append(f"**ATS Check — {check.name}**: {check.detail}")

    if match_result.missing_required_skills:
        top_missing = ", ".join(match_result.missing_required_skills[:5])
        tips.append(
            f"**Bridge Core JD Keywords ({jd.title})**: Your resume is missing required skills: {top_missing}. "
            "If you have hands-on experience with any of them, weave them explicitly into your Skills and Project bullets."
        )

    if not tips:
        tips.append(
            "**Strong Baseline Resume**: Structure, ATS hygiene, and keyword coverage look solid. "
            "Focus on tailoring your top 3 bullets to mirror the exact phrasing of the target job description."
        )

    # Create concrete before/after rewrite templates for weak bullets
    rewrites: List[Dict[str, str]] = []
    target_skill = (
        match_result.missing_required_skills[0]
        if match_result.missing_required_skills
        else (match_result.matched_skills[0] if match_result.matched_skills else "Python")
    )
    for wb in quality.weak_bullets[:3]:
        original = wb.text
        rewrites.append(
            {
                "before": original,
                "issue": wb.reason,
                "after_template": (
                    f"Engineered and deployed <feature/system> using {target_skill}, improving "
                    f"<speed/accuracy/reliability> by <X%> across <N users/records>."
                ),
            }
        )

    return tips, rewrites


def _try_gemini_suggestions(
    resume_text: str,
    jd: AnalyzedJD,
    match_result: MatchResult,
    quality: ResumeQualityResult,
) -> Optional[str]:
    """Optionally call Gemini API if GEMINI_API_KEY is configured. Returns None on fallback."""
    load_dotenv(override=True)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=api_key)
        prompt = (
            "You are a senior technical recruiter and career coach. Review this candidate's resume "
            f"against the target role '{jd.title}'. Keep recommendations concise, concrete, and honest "
            "(never invent fake experience).\n\n"
            f"Match Score: {match_result.overall_score}/100 ({match_result.label})\n"
            f"Matched Skills: {', '.join(match_result.matched_skills[:12]) or 'None'}\n"
            f"Missing Required Skills: {', '.join(match_result.missing_required_skills[:8]) or 'None'}\n"
            f"Resume Quality Score: {quality.overall_score}/100\n"
            f"Weak Bullets:\n"
            + "\n".join(f"- {wb.text}" for wb in quality.weak_bullets[:3])
            + "\n\nResume Excerpt:\n"
            + resume_text[:3500]
            + "\n\nProvide:\n1. Top 3 high-impact resume edits.\n"
            "2. 2 rewritten bullet point examples tailored to the target role (using placeholders like [X%] where metrics are needed).\n"
            "3. A 2-week quick-win portfolio project idea."
        )
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
        text = getattr(response, "text", None)
        if text and text.strip():
            return text.strip()
    except Exception:
        return None

    return None


def generate_improvement_suggestions(
    resume_text: str,
    jd: AnalyzedJD,
    match_result: MatchResult,
    quality: ResumeQualityResult,
    resources_path: Optional[str] = None,
    use_ai: bool = True,
) -> ImprovementSuggestions:
    """Generate full skill roadmap plus rule-based (and optional Gemini AI) suggestions."""
    roadmap = build_skill_roadmap(
        match_result=match_result,
        jd=jd,
        resources_path=resources_path,
    )
    tips, rewrites = _generate_rule_based_tips(quality, match_result, jd)

    ai_text: Optional[str] = None
    provider = "Offline Rule-Based Engine"
    if use_ai:
        ai_text = _try_gemini_suggestions(resume_text, jd, match_result, quality)
        if ai_text:
            provider = "Gemini API + Rule-Based Engine"

    return ImprovementSuggestions(
        roadmap=roadmap,
        rule_based_tips=tips,
        bullet_rewrites=rewrites,
        ai_suggestions=ai_text,
        ai_provider=provider,
    )
