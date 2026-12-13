"""Rule-based Resume Quality & ATS-Friendliness Scorer (0-100)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.experience_extractor import ExperienceProfile
from src.pdf_parser import PDFExtractionResult
from src.section_detector import DetectedSections
from src.skill_extractor import SkillExtractionResult

ACTION_VERBS = {
    "accelerated", "achieved", "architected", "automated", "built", "collaborated",
    "configured", "consolidated", "constructed", "created", "debugged", "decreased",
    "delivered", "deployed", "designed", "developed", "diagnosed", "drove", "engineered",
    "enhanced", "established", "evaluated", "executed", "expanded", "finetuned", "fine-tuned",
    "formulated", "generated", "implemented", "improved", "increased", "integrated",
    "launched", "led", "maintained", "managed", "mentored", "migrated", "modeled",
    "monitored", "optimized", "orchestrated", "organized", "owned", "parsed", "performed",
    "pioneered", "predicted", "presented", "processed", "produced", "programmed",
    "prototyped", "published", "reduced", "refactored", "researched", "resolved",
    "scaled", "secured", "shipped", "simplified", "solved", "spearheaded", "standardized",
    "streamlined", "tested", "trained", "transformed", "tuned", "validated", "visualized",
}

METRIC_RE = re.compile(
    r"(?:\d+(?:\.\d+)?%|\$\d+|\d+\+?\s*(?:x|ms|s|sec|minutes?|hrs?|hours?|days?|users?|requests?|req/s|rps|rows?|records?|models?|pipelines?|apis?|endpoints?|clients?|customers?|teams?|projects?|k|m|b)\b|\b\d{2,}\b)",
    re.IGNORECASE,
)


@dataclass
class ATSCheckItem:
    """Single ATS diagnostic check result."""

    name: str
    status: str  # "pass", "warn", "fail"
    detail: str


@dataclass
class WeakBullet:
    """Detected weak bullet point with diagnosis."""

    text: str
    reason: str


@dataclass
class ResumeQualityResult:
    """Overall Resume Quality Score (0-100) and diagnostic breakdown."""

    overall_score: float
    grade_label: str
    category_scores: Dict[str, float] = field(default_factory=dict)
    max_category_scores: Dict[str, float] = field(default_factory=dict)
    missing_sections: List[str] = field(default_factory=list)
    weak_bullets: List[WeakBullet] = field(default_factory=list)
    total_bullets_checked: int = 0
    bullets_with_metrics: int = 0
    bullets_with_action_verbs: int = 0
    formatting_issues: List[str] = field(default_factory=list)
    ats_checks: List[ATSCheckItem] = field(default_factory=list)
    word_count: int = 0


def _collect_candidate_bullets(
    raw_bullets: List[str], sections: DetectedSections
) -> List[str]:
    """Use extracted bullet lines or fallback to experience/projects sentence lines."""
    if raw_bullets:
        return raw_bullets

    fallback: List[str] = []
    for sec_name in ("experience", "projects"):
        body = sections.sections.get(sec_name, "")
        for line in body.splitlines():
            stripped = line.strip()
            if len(stripped.split()) >= 6:
                fallback.append(stripped)
    return fallback


def score_resume_quality(
    cleaned_text: str,
    raw_bullets: List[str],
    sections: DetectedSections,
    skills: SkillExtractionResult,
    exp_profile: ExperienceProfile,
    pdf_meta: Optional[PDFExtractionResult] = None,
) -> ResumeQualityResult:
    """Compute a 0-100 Resume Quality Score covering structure, bullets, length, and ATS."""
    words = cleaned_text.split()
    word_count = len(words)

    # 1. Section Completeness (25 pts)
    section_weights = {
        "education": 6.0,
        "skills": 6.0,
        "experience": 5.0,
        "projects": 4.0,
        "summary": 2.5,
        "certifications": 1.5,
    }
    section_score = sum(
        pts for sec, pts in section_weights.items() if sec in sections.found_sections
    )
    missing_sections = [
        sec for sec in section_weights if sec not in sections.found_sections
    ]

    # 2. Bullet Point & Impact Quality (25 pts)
    bullets = _collect_candidate_bullets(raw_bullets, sections)
    total_bullets = len(bullets)
    bullets_with_verbs = 0
    bullets_with_metrics = 0
    weak_bullets: List[WeakBullet] = []

    for b in bullets:
        first_word = re.sub(r"[^a-zA-Z\-]", "", b.split()[0]).lower() if b.split() else ""
        has_verb = first_word in ACTION_VERBS
        has_metric = bool(METRIC_RE.search(b))
        if has_verb:
            bullets_with_verbs += 1
        if has_metric:
            bullets_with_metrics += 1

        if not has_verb and not has_metric:
            weak_bullets.append(
                WeakBullet(
                    text=b[:160],
                    reason="Missing strong opening action verb and quantifiable metric (%, count, latency, or impact).",
                )
            )
        elif not has_verb:
            weak_bullets.append(
                WeakBullet(
                    text=b[:160],
                    reason=f"Starts weakly ('{first_word or '...'}'); open with a strong action verb like Built, Optimized, or Led.",
                )
            )
        elif not has_metric:
            weak_bullets.append(
                WeakBullet(
                    text=b[:160],
                    reason="No measurable outcome or number; add scale, speedup, accuracy, or user impact.",
                )
            )

    if total_bullets == 0:
        bullet_score = 6.0 if word_count >= 150 else 2.0
    else:
        verb_ratio = bullets_with_verbs / total_bullets
        metric_ratio = bullets_with_metrics / total_bullets
        bullet_score = round(min(25.0, 12.5 * verb_ratio + 12.5 * metric_ratio), 1)

    # 3. Length & Formatting (20 pts)
    formatting_issues: List[str] = []
    length_score = 20.0
    if word_count < 150:
        length_score -= 10.0
        formatting_issues.append(
            f"Resume is very short ({word_count} words). Aim for 350-750 words with concrete project and internship impact."
        )
    elif word_count < 260:
        length_score -= 4.0
        formatting_issues.append(
            f"Resume is slightly brief ({word_count} words). Expand project impact bullets."
        )
    elif word_count > 1100:
        length_score -= 5.0
        formatting_issues.append(
            f"Resume is lengthy ({word_count} words). Tighten bullets to keep recruiter scan time low."
        )

    page_count = pdf_meta.page_count if pdf_meta else 1
    if page_count > 2:
        length_score -= 5.0
        formatting_issues.append(
            f"Document spans {page_count} pages; students and early-career candidates should target 1-2 pages."
        )

    if len(raw_bullets) < 3:
        length_score -= 3.0
        formatting_issues.append(
            "Few bullet points detected. Use concise bullet points instead of dense paragraphs."
        )
    length_score = max(0.0, length_score)

    # 4. ATS Friendliness (30 pts)
    ats_checks: List[ATSCheckItem] = []
    ats_score = 0.0

    # Contact info (10 pts)
    contact = exp_profile.contact
    if contact.email and contact.phone:
        ats_score += 7.0
        ats_checks.append(
            ATSCheckItem("Contact Details", "pass", f"Found email ({contact.email}) and phone number.")
        )
    elif contact.email or contact.phone:
        ats_score += 4.0
        missing_c = "phone number" if contact.email else "email address"
        ats_checks.append(
            ATSCheckItem("Contact Details", "warn", f"Missing {missing_c} in header.")
        )
    else:
        ats_checks.append(
            ATSCheckItem("Contact Details", "fail", "No email or phone number detected.")
        )

    if contact.linkedin or contact.github:
        ats_score += 3.0
        links = [x for x in (contact.linkedin, contact.github) if x]
        ats_checks.append(
            ATSCheckItem("Professional Links", "pass", f"Found profile link(s): {', '.join(links)}.")
        )
    else:
        ats_checks.append(
            ATSCheckItem("Professional Links", "warn", "Add LinkedIn and/or GitHub profile URLs.")
        )

    # Keyword density (10 pts)
    skill_count = len(skills.all_skills)
    if skill_count >= 12:
        ats_score += 10.0
        ats_checks.append(
            ATSCheckItem("Keyword Density", "pass", f"Strong technical keyword coverage ({skill_count} recognized skills).")
        )
    elif skill_count >= 6:
        ats_score += 6.5
        ats_checks.append(
            ATSCheckItem("Keyword Density", "warn", f"Moderate keyword coverage ({skill_count} skills). Add role-specific tools and frameworks.")
        )
    else:
        ats_score += 2.5
        ats_checks.append(
            ATSCheckItem("Keyword Density", "fail", f"Low keyword coverage ({skill_count} skills). Include explicit tool and technology names.")
        )

    # Layout safety: no tables or embedded images (10 pts)
    has_tables = pdf_meta.has_tables if pdf_meta else False
    has_images = pdf_meta.has_images if pdf_meta else False
    is_multi_col = pdf_meta.is_multi_column if pdf_meta else False

    if not has_tables:
        ats_score += 5.0
        ats_checks.append(
            ATSCheckItem("Table-Free Layout", "pass", "No complex PDF tables detected.")
        )
    else:
        ats_score += 1.5
        ats_checks.append(
            ATSCheckItem("Table-Free Layout", "warn", "PDF tables detected; some legacy ATS parsers scramble table cells.")
        )

    if not has_images:
        ats_score += 5.0
        ats_checks.append(
            ATSCheckItem("Image-Free Text", "pass", "No embedded images/graphics obstructing text extraction.")
        )
    else:
        ats_score += 2.0
        ats_checks.append(
            ATSCheckItem("Image-Free Text", "warn", "Embedded images detected (e.g., icons, charts, or photo); keep content text-based.")
        )

    if is_multi_col:
        ats_checks.append(
            ATSCheckItem("Column Layout", "warn", "Multi-column layout detected; single-column layouts parse most reliably across ATS systems.")
        )

    overall = round(min(100.0, section_score + bullet_score + length_score + ats_score), 1)
    if overall >= 80:
        grade = "Excellent"
    elif overall >= 60:
        grade = "Good"
    elif overall >= 40:
        grade = "Fair"
    else:
        grade = "Needs Work"

    return ResumeQualityResult(
        overall_score=overall,
        grade_label=grade,
        category_scores={
            "Section Completeness": round(section_score, 1),
            "Bullet Impact & Metrics": round(bullet_score, 1),
            "Length & Formatting": round(length_score, 1),
            "ATS Friendliness": round(ats_score, 1),
        },
        max_category_scores={
            "Section Completeness": 25.0,
            "Bullet Impact & Metrics": 25.0,
            "Length & Formatting": 20.0,
            "ATS Friendliness": 30.0,
        },
        missing_sections=missing_sections,
        weak_bullets=weak_bullets[:6],
        total_bullets_checked=total_bullets,
        bullets_with_metrics=bullets_with_metrics,
        bullets_with_action_verbs=bullets_with_verbs,
        formatting_issues=formatting_issues,
        ats_checks=ats_checks,
        word_count=word_count,
    )
