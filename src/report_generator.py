"""Downloadable Markdown and PDF report generator for full analysis output."""

from __future__ import annotations

from datetime import datetime
from typing import List

from fpdf import FPDF, XPos, YPos

from src.career_recommender import CareerRecommendation
from src.experience_extractor import ExperienceProfile
from src.jd_analyzer import AnalyzedJD
from src.matcher import MatchResult
from src.resume_scorer import ResumeQualityResult
from src.skill_extractor import SkillExtractionResult
from src.suggestions import ImprovementSuggestions


def _latin1_safe(text: str) -> str:
    """Sanitize Unicode characters for FPDF core fonts."""
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2192": "->",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def generate_markdown_report(
    jd: AnalyzedJD,
    skills: SkillExtractionResult,
    exp: ExperienceProfile,
    match: MatchResult,
    quality: ResumeQualityResult,
    careers: List[CareerRecommendation],
    suggestions: ImprovementSuggestions,
) -> str:
    """Build a complete, formatted Markdown summary of the resume analysis."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines: List[str] = [
        "# AI-Powered Resume Analysis & Career Report",
        f"- **Generated:** {timestamp}",
        f"- **Target Role:** {jd.title}",
        f"- **Suggestion Engine:** {suggestions.ai_provider}",
        "",
        "## 1. Executive Summary",
        f"- **JD Match Score:** {match.overall_score:.1f}/100 ({match.label})",
        f"  - Skill Match (40%): {match.skill_score:.1f}%",
        f"  - Semantic Similarity (30%): {match.semantic_score:.1f}% ({match.semantic_method})",
        f"  - Experience Relevance (15%): {match.experience_score:.1f}%",
        f"  - Keyword / TF-IDF Similarity (15%): {match.tfidf_score:.1f}%",
        f"- **Resume Quality & ATS Score:** {quality.overall_score:.1f}/100 ({quality.grade_label})",
        f"- **Extracted Experience:** {exp.total_years:.1f} years | **Projects:** {exp.project_count} | **Skills Detected:** {len(skills.all_skills)}",
        "",
        "## 2. Skills Breakdown",
    ]

    for cat, cat_skills in skills.skills_by_category.items():
        lines.append(f"- **{cat}:** {', '.join(cat_skills)}")

    lines.extend(
        [
            "",
            "## 3. Missing Skills Analysis",
            f"- **Matched Skills ({len(match.matched_skills)}):** {', '.join(match.matched_skills) or 'None'}",
            f"- **Missing Required Skills ({len(match.missing_required_skills)}):** {', '.join(match.missing_required_skills) or 'None'}",
            f"- **Missing Preferred Skills ({len(match.missing_preferred_skills)}):** {', '.join(match.missing_preferred_skills) or 'None'}",
            "",
            "## 4. Top 5 Career Path Recommendations",
        ]
    )

    for rank, rec in enumerate(careers, start=1):
        lines.append(
            f"{rank}. **{rec.title}** — **{rec.match_score:.1f}/100 ({rec.label})**: {rec.why_it_fits}"
        )

    lines.extend(["", "## 5. Skill Improvement Roadmap"])
    if suggestions.roadmap:
        for step in suggestions.roadmap:
            lines.append(
                f"{step.step_order}. **{step.skill}** ({step.priority} | {step.estimated_time} | {step.resource_type}) — {step.recommended_resource}: {step.action_plan}"
            )
    else:
        lines.append("- No missing target skills identified. Focus on advanced system design and measurable project depth.")

    lines.extend(["", "## 6. Resume & ATS Improvement Suggestions"])
    for tip in suggestions.rule_based_tips:
        lines.append(f"- {tip.replace('**', '')}")

    if suggestions.ai_suggestions:
        lines.extend(["", "### AI-Generated Suggestions (Gemini)", suggestions.ai_suggestions])

    return "\n".join(lines)


def generate_pdf_report(
    jd: AnalyzedJD,
    skills: SkillExtractionResult,
    exp: ExperienceProfile,
    match: MatchResult,
    quality: ResumeQualityResult,
    careers: List[CareerRecommendation],
    suggestions: ImprovementSuggestions,
) -> bytes:
    """Render the full analysis report as downloadable PDF bytes."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def write_heading(text: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(30, 58, 138)
        pdf.ln(3)
        pdf.cell(pdf.epw, 8, _latin1_safe(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_text_color(30, 41, 59)

    def write_body(text: str, bold_prefix: str = "") -> None:
        pdf.set_x(pdf.l_margin)
        if bold_prefix:
            pdf.set_font("Helvetica", "B", 10)
            pdf.write(5.5, _latin1_safe(bold_prefix))
            pdf.set_font("Helvetica", "", 10)
            pdf.write(5.5, _latin1_safe(text))
            pdf.ln(6.5)
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(pdf.epw, 5.5, _latin1_safe(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(1)

    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(pdf.epw, 10, _latin1_safe("AI-Powered Resume Analysis & Career Report"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(
        pdf.epw,
        6,
        _latin1_safe(
            f"Target Role: {jd.title}  |  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Engine: {suggestions.ai_provider}"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    write_heading("1. Match & Quality Summary")
    write_body(
        f"{match.overall_score:.1f}/100 ({match.label}) — Skill: {match.skill_score:.1f}%, "
        f"Semantic: {match.semantic_score:.1f}%, Experience: {match.experience_score:.1f}%, TF-IDF: {match.tfidf_score:.1f}%",
        bold_prefix="JD Match Score: ",
    )
    write_body(
        f"{quality.overall_score:.1f}/100 ({quality.grade_label}) | Words: {quality.word_count} | "
        f"Experience: {exp.total_years:.1f} yrs | Projects: {exp.project_count}",
        bold_prefix="Resume Quality Score: ",
    )

    write_heading("2. Skills & Gap Summary")
    write_body(", ".join(match.matched_skills) or "None", bold_prefix="Matched Skills: ")
    write_body(
        ", ".join(match.missing_required_skills) or "None",
        bold_prefix="Missing Required Skills: ",
    )
    write_body(
        ", ".join(match.missing_preferred_skills) or "None",
        bold_prefix="Missing Preferred Skills: ",
    )

    write_heading("3. Top 5 Recommended Career Paths")
    for idx, rec in enumerate(careers, start=1):
        write_body(
            f"{rec.match_score:.1f}/100 ({rec.label}) - {rec.why_it_fits}",
            bold_prefix=f"{idx}. {rec.title}: ",
        )

    write_heading("4. Prioritized Skill Learning Roadmap")
    if suggestions.roadmap:
        for step in suggestions.roadmap:
            write_body(
                f"[{step.priority} | {step.estimated_time} | {step.resource_type}] "
                f"{step.recommended_resource} - {step.action_plan}",
                bold_prefix=f"Step {step.step_order} ({step.skill}): ",
            )
    else:
        write_body("All target role skills are present on your resume.")

    write_heading("5. Resume & ATS Recommendations")
    for tip in suggestions.rule_based_tips:
        clean_tip = tip.replace("**", "")
        write_body(f"- {clean_tip}")

    if suggestions.ai_suggestions:
        write_heading("6. AI Coach Suggestions (Gemini)")
        write_body(suggestions.ai_suggestions.replace("**", ""))

    output = pdf.output()
    if isinstance(output, (bytes, bytearray)):
        return bytes(output)
    return bytes(output.encode("latin-1"))
