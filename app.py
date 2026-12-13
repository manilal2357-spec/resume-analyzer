"""AI-Powered Resume Analyzer and Career Recommendation System (Streamlit App)."""

from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

try:
    import spacy
except (ImportError, OSError):
    spacy = None

try:
    from sentence_transformers import SentenceTransformer
except (ImportError, OSError):
    SentenceTransformer = None

from src.career_recommender import CareerRecommendation, recommend_careers
from src.experience_extractor import ExperienceProfile, extract_experience_profile
from src.jd_analyzer import (
    AnalyzedJD,
    analyze_custom_jd,
    analyze_predefined_role,
    load_jobs_catalog,
)
from src.matcher import MatchResult, match_resume_to_jd
from src.pdf_parser import PDFExtractionResult, PDFValidationError, extract_text_from_pdf
from src.report_generator import generate_markdown_report, generate_pdf_report
from src.resume_scorer import ResumeQualityResult, score_resume_quality
from src.section_detector import DetectedSections, detect_sections
from src.skill_extractor import SkillExtractionResult, extract_skills
from src.suggestions import ImprovementSuggestions, generate_improvement_suggestions
from src.text_cleaner import clean_resume_text, extract_bullet_lines

load_dotenv(override=False)

APP_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = APP_DIR / "sample_data"

# Consistent color palette: green = good, red = missing, amber = partial
COLOR_GREEN = "#16a34a"
COLOR_GREEN_BG = "#dcfce7"
COLOR_AMBER = "#d97706"
COLOR_AMBER_BG = "#fef3c7"
COLOR_RED = "#dc2626"
COLOR_RED_BG = "#fee2e2"
COLOR_BLUE = "#2563eb"
COLOR_BLUE_BG = "#dbeafe"
COLOR_SLATE = "#475569"
COLOR_SLATE_BG = "#f1f5f9"

st.set_page_config(
    page_title="AI Resume Analyzer & Career Recommender",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
    .chip-wrap { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 12px 0; }
    .chip {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 500;
        border: 1px solid transparent;
    }
    .chip-green { background: #dcfce7; color: #166534; border-color: #86efac; }
    .chip-red { background: #fee2e2; color: #991b1b; border-color: #fca5a5; }
    .chip-amber { background: #fef3c7; color: #92400e; border-color: #fcd34d; }
    .chip-blue { background: #dbeafe; color: #1e40af; border-color: #93c5fd; }
    .chip-slate { background: #f1f5f9; color: #334155; border-color: #cbd5e1; }
    .status-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 6px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .card-title { font-size: 1.05rem; font-weight: 700; color: #0f172a; margin-bottom: 4px; }
    .card-sub { font-size: 0.88rem; color: #475569; margin-bottom: 8px; }
    .empty-hero {
        background: linear-gradient(135deg, #eff6ff 0%, #f8fafc 100%);
        border: 1px solid #bfdbfe;
        border-radius: 14px;
        padding: 28px;
        margin-bottom: 18px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading spaCy NLP model...")
def load_spacy_model() -> Any:
    """Load and cache spaCy en_core_web_sm model."""
    if spacy is None:
        return None
    try:
        return spacy.load("en_core_web_sm")
    except (OSError, Exception):
        return None


@st.cache_resource(show_spinner="Loading semantic embedding model (all-MiniLM-L6-v2)...")
def load_embedding_model() -> Any:
    """Load and cache sentence-transformers all-MiniLM-L6-v2 model."""
    if SentenceTransformer is None:
        return None
    try:
        return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        return None


def _render_chips(items: List[str], variant: str = "blue") -> str:
    """Render HTML skill chips safely escaped."""
    if not items:
        return '<span style="color:#64748b;font-size:0.88rem;">None</span>'
    chips = "".join(
        f'<span class="chip chip-{variant}">{html.escape(item)}</span>' for item in items
    )
    return f'<div class="chip-wrap">{chips}</div>'


def _label_colors(label: str) -> tuple[str, str]:
    """Return (text_color, bg_color) for Poor / Fair / Good / Excellent."""
    if label == "Excellent":
        return "#166534", COLOR_GREEN_BG
    if label == "Good":
        return "#1e40af", COLOR_BLUE_BG
    if label == "Fair":
        return "#92400e", COLOR_AMBER_BG
    return "#991b1b", COLOR_RED_BG


def _make_gauge_chart(score: float, title: str, label: str) -> go.Figure:
    """Build a Plotly gauge chart for 0-100 scores."""
    bar_color = (
        COLOR_GREEN
        if score >= 80
        else COLOR_BLUE
        if score >= 60
        else COLOR_AMBER
        if score >= 40
        else COLOR_RED
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "/100", "font": {"size": 34}},
            title={"text": f"{title}<br><span style='font-size:0.85em;color:{bar_color}'><b>{label}</b></span>"},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 40], "color": "#fee2e2"},
                    {"range": [40, 60], "color": "#fef3c7"},
                    {"range": [60, 80], "color": "#dbeafe"},
                    {"range": [80, 100], "color": "#dcfce7"},
                ],
                "threshold": {
                    "line": {"color": "#0f172a", "width": 3},
                    "thickness": 0.75,
                    "value": score,
                },
            },
        )
    )
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=55, b=10))
    return fig


def _make_breakdown_bar(match: MatchResult) -> go.Figure:
    """Build a Plotly bar chart showing the 4 weighted JD Match components."""
    labels = [
        "Skill Match (40%)",
        "Semantic Sim. (30%)",
        "Experience (15%)",
        "TF-IDF Keywords (15%)",
    ]
    values = [
        match.skill_score,
        match.semantic_score,
        match.experience_score,
        match.tfidf_score,
    ]
    colors = [
        COLOR_GREEN if v >= 70 else COLOR_AMBER if v >= 45 else COLOR_RED
        for v in values
    ]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Score Component Breakdown",
        xaxis=dict(range=[0, 112], title="Component Score (%)"),
        yaxis=dict(autorange="reversed"),
        height=300,
        margin=dict(l=10, r=25, t=45, b=30),
    )
    return fig


def _make_radar_chart(coverage: Dict[str, Dict[str, Any]]) -> Optional[go.Figure]:
    """Build a Plotly radar chart comparing resume coverage vs JD requirements by category."""
    if not coverage or len(coverage) < 3:
        return None
    categories = list(coverage.keys())
    resume_vals = [coverage[c]["resume_coverage_pct"] for c in categories]
    jd_vals = [coverage[c]["jd_requirement_pct"] for c in categories]

    # Close polygon
    cats_closed = categories + [categories[0]]
    res_closed = resume_vals + [resume_vals[0]]
    jd_closed = jd_vals + [jd_vals[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=jd_closed,
            theta=cats_closed,
            fill="toself",
            name="JD Target (100%)",
            line_color=COLOR_AMBER,
            fillcolor="rgba(217, 119, 6, 0.14)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=res_closed,
            theta=cats_closed,
            fill="toself",
            name="Your Resume Coverage",
            line_color=COLOR_GREEN,
            fillcolor="rgba(22, 163, 74, 0.25)",
        )
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        title="Skill Coverage vs. Job Requirements by Category",
        height=390,
        margin=dict(l=55, r=55, t=55, b=35),
        legend=dict(orientation="h", y=-0.12),
    )
    return fig


def _make_career_chart(careers: List[CareerRecommendation]) -> go.Figure:
    """Horizontal bar chart comparing Top 5 recommended career paths."""
    titles = [c.title for c in careers]
    scores = [c.match_score for c in careers]
    colors = [
        COLOR_GREEN if s >= 80 else COLOR_BLUE if s >= 60 else COLOR_AMBER if s >= 40 else COLOR_RED
        for s in scores
    ]
    fig = go.Figure(
        go.Bar(
            x=scores,
            y=titles,
            orientation="h",
            marker_color=colors,
            text=[f"{s:.1f}%" for s in scores],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Top 5 Career Fit Scores",
        xaxis=dict(range=[0, 112], title="Overall Fit Score (%)"),
        yaxis=dict(autorange="reversed"),
        height=280,
        margin=dict(l=10, r=25, t=45, b=30),
    )
    return fig


def _make_quality_chart(quality: ResumeQualityResult) -> go.Figure:
    """Bar chart showing Resume Quality Score normalized to 100% per rubric category."""
    cats = list(quality.category_scores.keys())
    pcts = [
        round(100.0 * quality.category_scores[c] / quality.max_category_scores[c], 1)
        for c in cats
    ]
    raw_labels = [
        f"{quality.category_scores[c]:.1f} / {quality.max_category_scores[c]:.0f} ({pcts[i]:.0f}%)"
        for i, c in enumerate(cats)
    ]
    colors = [
        COLOR_GREEN if p >= 75 else COLOR_AMBER if p >= 50 else COLOR_RED
        for p in pcts
    ]
    fig = go.Figure(
        go.Bar(
            x=pcts,
            y=cats,
            orientation="h",
            marker_color=colors,
            text=raw_labels,
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Resume Quality Rubric Breakdown",
        xaxis=dict(range=[0, 125], title="Completion (%)"),
        yaxis=dict(autorange="reversed"),
        height=270,
        margin=dict(l=10, r=25, t=45, b=30),
    )
    return fig


def _render_empty_state() -> None:
    """Render welcome instructions before an analysis is triggered."""
    st.markdown(
        """
        <div class="empty-hero">
            <h2 style="margin-top:0;color:#0f172a;">🎯 AI-Powered Resume Analyzer & Career Recommendation System</h2>
            <p style="font-size:1.02rem;color:#334155;margin-bottom:0;">
                Upload your resume PDF, pick a target career role or paste a job description, and click
                <strong>Analyze Resume</strong> in the sidebar to uncover skill gaps, ATS bottlenecks,
                best-fit career paths, and a prioritized learning roadmap.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="card">
                <div class="card-title">1. Upload Resume PDF</div>
                <div class="card-sub">Supports single- and multi-column text PDFs up to 5 MB. Or test immediately with built-in sample resumes in the sidebar.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="card">
                <div class="card-title">2. Choose Target Role / JD</div>
                <div class="card-sub">Select from 12 curated tech roles (ML Engineer, Full Stack, Data Analyst, Cybersecurity, etc.) or paste any custom job posting.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="card">
                <div class="card-title">3. Actionable Insights</div>
                <div class="card-sub">Get a weighted 0-100 JD Match Score, category radar gap analysis, Top 5 career fits, ATS audit, and downloadable PDF/Markdown reports.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    load_dotenv(override=True)
    roles = load_jobs_catalog()
    role_titles = [r["title"] for r in roles]

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("📄 Resume & Target JD")

        source_mode = st.radio(
            "Resume Source",
            ["Upload PDF", "Use Sample Resume"],
            horizontal=True,
        )

        uploaded_bytes: Optional[bytes] = None
        uploaded_name: str = ""

        if source_mode == "Upload PDF":
            uploaded_file = st.file_uploader(
                "Upload Resume (PDF, max 5 MB)",
                type=["pdf"],
                help="Text-based PDFs exported from Word, Google Docs, or LaTeX work best.",
            )
            if uploaded_file is not None:
                uploaded_bytes = uploaded_file.getvalue()
                uploaded_name = uploaded_file.name
        else:
            sample_pdfs = sorted(SAMPLE_DIR.glob("*.pdf"))
            if sample_pdfs:
                sample_names = [p.name for p in sample_pdfs]
                chosen_sample = st.selectbox("Select Sample Resume", sample_names)
                sample_path = SAMPLE_DIR / chosen_sample
                uploaded_bytes = sample_path.read_bytes()
                uploaded_name = chosen_sample
            else:
                st.warning("No sample PDFs found in sample_data/.")

        st.divider()
        jd_mode = st.radio(
            "Target Job Source",
            ["Predefined Role", "Paste Custom JD"],
            horizontal=True,
        )

        selected_role_title = role_titles[0] if role_titles else ""
        custom_jd_title = ""
        custom_jd_text = ""

        if jd_mode == "Predefined Role":
            selected_role_title = st.selectbox("Select Target Role", role_titles)
            matched_role = next(r for r in roles if r["title"] == selected_role_title)
            with st.expander("Preview Role Requirements"):
                st.caption(matched_role["description"])
                st.markdown(f"**Required:** {', '.join(matched_role['required_skills'])}")
                st.markdown(f"**Preferred:** {', '.join(matched_role['preferred_skills'])}")
        else:
            sample_jds = sorted(SAMPLE_DIR.glob("sample_jd_*.txt"))
            if sample_jds:
                jd_preset = st.selectbox(
                    "Optional: Load Sample JD",
                    ["(Write / Paste My Own)"] + [p.name for p in sample_jds],
                )
                if jd_preset != "(Write / Paste My Own)":
                    custom_jd_text = (SAMPLE_DIR / jd_preset).read_text(encoding="utf-8")

            custom_jd_title = st.text_input(
                "Target Role Title (optional)",
                placeholder="e.g., Junior ML Engineer",
            )
            custom_jd_text = st.text_area(
                "Paste Job Description",
                value=custom_jd_text,
                height=190,
                placeholder="Paste required & preferred qualifications here...",
            )

        st.divider()
        has_gemini_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
        use_ai = st.checkbox(
            "Enable Gemini AI Suggestions",
            value=has_gemini_key,
            disabled=not has_gemini_key,
            help=(
                "Configure GEMINI_API_KEY in .env to enable AI-written bullet rewrites. "
                "Works 100% offline with the rule-based engine when disabled."
            ),
        )
        if not has_gemini_key:
            st.caption("Engine: **Offline Rule-Based** (no API key required)")
        else:
            st.caption("Engine: **Gemini API + Rule-Based Fallback**")

        analyze_clicked = st.button(
            "🚀 Analyze Resume",
            type="primary",
            use_container_width=True,
        )
        st.caption("🔒 Privacy: Resumes are processed locally in memory and never saved.")

    # ---------------- Trigger Analysis ----------------
    if analyze_clicked:
        if not uploaded_bytes:
            st.error("Please upload a resume PDF or choose a sample resume first.")
            return

        try:
            with st.spinner("Extracting and cleaning PDF text..."):
                pdf_result: PDFExtractionResult = extract_text_from_pdf(
                    uploaded_bytes, filename=uploaded_name
                )
                raw_bullets = extract_bullet_lines(pdf_result.text)
                cleaned_text = clean_resume_text(pdf_result.text)

            nlp = load_spacy_model()
            embedder = load_embedding_model()

            with st.spinner("Detecting sections, skills, and experience..."):
                sections: DetectedSections = detect_sections(cleaned_text)
                resume_skills: SkillExtractionResult = extract_skills(
                    cleaned_text, nlp=nlp, include_unknown=False
                )
                exp_profile: ExperienceProfile = extract_experience_profile(
                    cleaned_text, sections.sections, nlp=nlp
                )

            with st.spinner("Matching against job requirements & ranking career paths..."):
                if jd_mode == "Predefined Role":
                    role_obj = next(r for r in roles if r["title"] == selected_role_title)
                    analyzed_jd: AnalyzedJD = analyze_predefined_role(role_obj, nlp=nlp)
                else:
                    analyzed_jd = analyze_custom_jd(
                        custom_jd_text, title=custom_jd_title, nlp=nlp
                    )

                match_result: MatchResult = match_resume_to_jd(
                    resume_text=cleaned_text,
                    resume_skills=resume_skills,
                    exp_profile=exp_profile,
                    jd=analyzed_jd,
                    embedder=embedder,
                )
                careers: List[CareerRecommendation] = recommend_careers(
                    resume_text=cleaned_text,
                    resume_skills=resume_skills,
                    exp_profile=exp_profile,
                    embedder=embedder,
                    top_k=5,
                )
                quality: ResumeQualityResult = score_resume_quality(
                    cleaned_text=cleaned_text,
                    raw_bullets=raw_bullets,
                    sections=sections,
                    skills=resume_skills,
                    exp_profile=exp_profile,
                    pdf_meta=pdf_result,
                )
                suggestions: ImprovementSuggestions = generate_improvement_suggestions(
                    resume_text=cleaned_text,
                    jd=analyzed_jd,
                    match_result=match_result,
                    quality=quality,
                    use_ai=use_ai,
                )

                md_report = generate_markdown_report(
                    analyzed_jd, resume_skills, exp_profile, match_result, quality, careers, suggestions
                )
                pdf_report = generate_pdf_report(
                    analyzed_jd, resume_skills, exp_profile, match_result, quality, careers, suggestions
                )

            st.session_state["analysis"] = {
                "filename": uploaded_name,
                "pdf_result": pdf_result,
                "cleaned_text": cleaned_text,
                "sections": sections,
                "resume_skills": resume_skills,
                "exp_profile": exp_profile,
                "analyzed_jd": analyzed_jd,
                "match_result": match_result,
                "careers": careers,
                "quality": quality,
                "suggestions": suggestions,
                "md_report": md_report,
                "pdf_report": pdf_report,
            }
        except PDFValidationError as exc:
            st.error(f"PDF Validation Error: {exc}")
            return
        except ValueError as exc:
            st.error(f"Input Error: {exc}")
            return
        except Exception as exc:
            st.error(f"Unexpected analysis error: {exc}")
            return

    if "analysis" not in st.session_state:
        _render_empty_state()
        return

    # ---------------- Render Results ----------------
    data = st.session_state["analysis"]
    pdf_result = data["pdf_result"]
    cleaned_text = data["cleaned_text"]
    sections = data["sections"]
    resume_skills = data["resume_skills"]
    exp_profile = data["exp_profile"]
    analyzed_jd = data["analyzed_jd"]
    match_result = data["match_result"]
    careers = data["careers"]
    quality = data["quality"]
    suggestions = data["suggestions"]

    st.title("🎯 Resume Analysis & Career Dashboard")
    st.caption(
        f"Resume: **{data['filename']}**  |  Target Role: **{analyzed_jd.title}**  |  "
        f"Suggestions: **{suggestions.ai_provider}**"
    )

    for warn in pdf_result.warnings:
        st.warning(warn)

    tab_overview, tab_skills, tab_match, tab_missing, tab_careers, tab_improve = st.tabs(
        [
            "Overview",
            "Skills & Experience",
            "JD Match",
            "Missing Skills",
            "Career Paths",
            "Improvements",
        ]
    )

    # ---------------- Tab 1: Overview ----------------
    with tab_overview:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "JD Match Score",
            f"{match_result.overall_score:.1f}/100",
            match_result.label,
        )
        k2.metric(
            "Resume Quality Score",
            f"{quality.overall_score:.1f}/100",
            quality.grade_label,
        )
        k3.metric(
            "Experience & Projects",
            f"{exp_profile.total_years:.1f} yrs",
            f"{exp_profile.project_count} project(s)",
        )
        k4.metric(
            "Skills Detected",
            f"{len(resume_skills.all_skills)}",
            f"{len(match_result.matched_skills)} matched to JD",
        )

        st.divider()
        ov_left, ov_right = st.columns([1.2, 1])
        with ov_left:
            st.subheader("Quick Summary")
            fg, bg = _label_colors(match_result.label)
            st.markdown(
                f"""
                <div class="card">
                    <div class="card-title">Target Fit: {html.escape(analyzed_jd.title)}
                        <span class="status-badge" style="color:{fg};background:{bg};margin-left:8px;">
                            {match_result.label} ({match_result.overall_score:.1f}/100)
                        </span>
                    </div>
                    <div class="card-sub">
                        Matched <strong>{len(match_result.matched_required_skills)}/{len(analyzed_jd.required_skills)}</strong> required skills and
                        <strong>{len(match_result.matched_preferred_skills)}/{len(analyzed_jd.preferred_skills)}</strong> preferred skills.
                        Top recommended career overall: <strong>{html.escape(careers[0].title if careers else 'N/A')}</strong>
                        ({careers[0].match_score:.1f}/100).
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "⬇️ Download Report (Markdown)",
                data=data["md_report"],
                file_name="resume_analysis_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
            dl2.download_button(
                "⬇️ Download Report (PDF)",
                data=data["pdf_report"],
                file_name="resume_analysis_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        with ov_right:
            st.subheader("PDF & Parsing Metadata")
            st.write(
                f"- **Extractor Used:** `{pdf_result.method}`\n"
                f"- **Pages:** {pdf_result.page_count} | **Words:** {quality.word_count}\n"
                f"- **Multi-Column Detected:** {'Yes (column-aware crop)' if pdf_result.is_multi_column else 'No'}\n"
                f"- **Sections Detected:** {', '.join(s.title() for s in sections.found_sections) or 'None'}"
            )

        with st.expander("📄 Extracted Text Preview"):
            st.text_area(
                "Cleaned Resume Text",
                value=cleaned_text,
                height=320,
                disabled=True,
                label_visibility="collapsed",
            )

    # ---------------- Tab 2: Skills & Experience ----------------
    with tab_skills:
        st.subheader("Categorized Skills Extracted from Resume")
        if resume_skills.skills_by_category:
            cols = st.columns(2)
            for idx, (cat, skill_list) in enumerate(resume_skills.skills_by_category.items()):
                with cols[idx % 2]:
                    st.markdown(f"**{cat}** ({len(skill_list)})")
                    st.markdown(_render_chips(skill_list, "blue"), unsafe_allow_html=True)
        else:
            st.info("No taxonomy skills matched. Ensure your resume lists tools and technologies explicitly.")

        st.divider()
        st.subheader("Structured Experience, Education & Credentials")
        s_col1, s_col2 = st.columns(2)

        with s_col1:
            st.markdown(
                f"""
                <div class="card">
                    <div class="card-title">💼 Work & Internship Experience ({exp_profile.total_years:.1f} yrs total)</div>
                    <div class="card-sub">Recognized Job Titles: {html.escape(', '.join(exp_profile.job_titles) or 'None detected')}</div>
                    <div class="card-sub">Organizations: {html.escape(', '.join(exp_profile.companies) or 'None detected')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if exp_profile.experiences:
                for exp in exp_profile.experiences:
                    st.markdown(
                        f"- **{exp.title}** at *{exp.company}* — `{exp.date_range}` ({exp.duration_months} mos)"
                    )
            else:
                st.caption("No dated work experience entries detected.")

            st.markdown(f"#### 🛠️ Projects ({exp_profile.project_count})")
            if exp_profile.projects:
                for proj in exp_profile.projects:
                    st.markdown(f"- {proj}")
            else:
                st.caption("No dedicated Projects entries detected.")

        with s_col2:
            st.markdown("#### 🎓 Education")
            if exp_profile.education:
                for edu in exp_profile.education:
                    st.markdown(
                        f"""
                        <div class="card">
                            <div class="card-title">{html.escape(edu.degree)}</div>
                            <div class="card-sub">{html.escape(edu.institution)} • Year: {html.escape(edu.year)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No formal degree lines detected.")

            st.markdown("#### 📜 Certifications")
            if exp_profile.certifications:
                for cert in exp_profile.certifications:
                    st.markdown(f"- {cert}")
            else:
                st.caption("No certifications section detected.")

            st.markdown("#### 📬 Contact Info Detected")
            c = exp_profile.contact
            st.write(
                f"- **Email:** {c.email or 'Not detected'}\n"
                f"- **Phone:** {c.phone or 'Not detected'}\n"
                f"- **LinkedIn:** {c.linkedin or 'Not detected'}\n"
                f"- **GitHub:** {c.github or 'Not detected'}"
            )

    # ---------------- Tab 3: JD Match ----------------
    with tab_match:
        st.subheader(f"Job Description Match — {analyzed_jd.title}")
        g_col, b_col = st.columns([1, 1.35])
        with g_col:
            st.plotly_chart(
                _make_gauge_chart(
                    match_result.overall_score, "Overall JD Match", match_result.label
                ),
                use_container_width=True,
            )
        with b_col:
            st.plotly_chart(
                _make_breakdown_bar(match_result),
                use_container_width=True,
            )

        st.info(
            "**Scoring Formula:** `40%` Weighted Skill Match (Required = 1.0x, Preferred = 0.5x) + "
            f"`30%` Semantic Similarity (`{match_result.semantic_method}`) + "
            "`15%` Experience Relevance (Years & Title) + `15%` TF-IDF Keyword Similarity. "
            "Labels: Poor (<40), Fair (40-60), Good (60-80), Excellent (80+)."
        )

    # ---------------- Tab 4: Missing Skills ----------------
    with tab_missing:
        st.subheader("Skills Gap Analysis")
        ms1, ms2, ms3 = st.columns(3)
        with ms1:
            st.markdown(f"#### ✅ Matched Skills ({len(match_result.matched_skills)})")
            st.markdown(
                _render_chips(match_result.matched_skills, "green"),
                unsafe_allow_html=True,
            )
        with ms2:
            st.markdown(
                f"#### 🚨 Missing Required ({len(match_result.missing_required_skills)})"
            )
            st.markdown(
                _render_chips(match_result.missing_required_skills, "red"),
                unsafe_allow_html=True,
            )
        with ms3:
            st.markdown(
                f"#### ⚠️ Missing Preferred ({len(match_result.missing_preferred_skills)})"
            )
            st.markdown(
                _render_chips(match_result.missing_preferred_skills, "amber"),
                unsafe_allow_html=True,
            )

        st.divider()
        r_left, r_right = st.columns([1.2, 1])
        with r_left:
            radar_fig = _make_radar_chart(match_result.category_coverage)
            if radar_fig is not None:
                st.plotly_chart(radar_fig, use_container_width=True)
            else:
                st.info("Fewer than 3 skill categories found in JD; radar chart requires 3+ categories.")

        with r_right:
            st.markdown("#### Prioritized Missing Skills")
            priority_rows = []
            for sk in match_result.missing_required_skills:
                priority_rows.append(
                    {
                        "Skill": sk,
                        "Priority": "Required (High)",
                        "Category": analyzed_jd.skill_categories.get(sk, "General"),
                        "JD Mentions": analyzed_jd.skill_counts.get(sk, 1),
                    }
                )
            for sk in match_result.missing_preferred_skills:
                priority_rows.append(
                    {
                        "Skill": sk,
                        "Priority": "Preferred (Medium)",
                        "Category": analyzed_jd.skill_categories.get(sk, "General"),
                        "JD Mentions": analyzed_jd.skill_counts.get(sk, 1),
                    }
                )
            if priority_rows:
                st.dataframe(priority_rows, use_container_width=True, hide_index=True)
            else:
                st.success("You matched every required and preferred skill in this job description!")

            if analyzed_jd.unknown_terms:
                st.caption(
                    f"Additional unrecognized JD terms detected: {', '.join(analyzed_jd.unknown_terms[:10])}"
                )

    # ---------------- Tab 5: Career Paths ----------------
    with tab_careers:
        st.subheader("Top 5 Recommended Career Paths")
        if careers:
            st.plotly_chart(_make_career_chart(careers), use_container_width=True)
            for rank, rec in enumerate(careers, start=1):
                fg, bg = _label_colors(rec.label)
                with st.container():
                    st.markdown(
                        f"""
                        <div class="card">
                            <div class="card-title">#{rank} {html.escape(rec.title)}
                                <span style="font-size:0.85rem;color:#64748b;font-weight:500;">({html.escape(rec.category)})</span>
                                <span class="status-badge" style="color:{fg};background:{bg};float:right;">
                                    {rec.match_score:.1f}/100 • {rec.label}
                                </span>
                            </div>
                            <div class="card-sub">
                                Skill Match: <strong>{rec.skill_score:.1f}%</strong> &nbsp;|&nbsp;
                                Semantic Fit: <strong>{rec.semantic_score:.1f}%</strong>
                            </div>
                            <p style="margin:6px 0 8px 0;color:#1e293b;font-size:0.93rem;">{html.escape(rec.why_it_fits)}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    c_m, c_g = st.columns(2)
                    with c_m:
                        st.caption("Matched Skills")
                        st.markdown(
                            _render_chips(rec.matched_skills[:8], "green"),
                            unsafe_allow_html=True,
                        )
                    with c_g:
                        st.caption("Top Missing Required Skills")
                        st.markdown(
                            _render_chips(rec.missing_required_skills[:5], "red"),
                            unsafe_allow_html=True,
                        )
        else:
            st.info("No career roles loaded from data/jobs.json.")

    # ---------------- Tab 6: Improvements ----------------
    with tab_improve:
        st.subheader("Resume Quality Score & Improvement Roadmap")
        q_col1, q_col2 = st.columns([1, 1.35])
        with q_col1:
            st.plotly_chart(
                _make_gauge_chart(
                    quality.overall_score, "Resume Quality & ATS", quality.grade_label
                ),
                use_container_width=True,
            )
        with q_col2:
            st.plotly_chart(_make_quality_chart(quality), use_container_width=True)

        st.divider()
        a_col, s_col = st.columns(2)
        with a_col:
            st.markdown("#### 🤖 ATS-Friendliness Audit")
            for chk in quality.ats_checks:
                icon = "✅" if chk.status == "pass" else "⚠️" if chk.status == "warn" else "❌"
                st.markdown(f"{icon} **{chk.name}:** {chk.detail}")

            if quality.missing_sections:
                st.warning(
                    "Missing standard sections: "
                    + ", ".join(s.title() for s in quality.missing_sections)
                )

        with s_col:
            st.markdown("#### ✍️ Actionable Resume Suggestions")
            for tip in suggestions.rule_based_tips:
                st.markdown(f"- {tip}")

        if quality.weak_bullets:
            st.divider()
            st.markdown("#### 🔍 Weak Bullet Points & Rewrite Templates")
            for rw in suggestions.bullet_rewrites:
                st.markdown(
                    f"""
                    <div class="card">
                        <div class="card-sub"><strong>Original:</strong> "{html.escape(rw['before'])}"</div>
                        <div class="card-sub" style="color:#b45309;"><strong>Issue:</strong> {html.escape(rw['issue'])}</div>
                        <div style="color:#166534;font-size:0.9rem;"><strong>Try instead:</strong> {html.escape(rw['after_template'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if suggestions.ai_suggestions:
            st.divider()
            st.markdown("#### ✨ Gemini AI Tailored Suggestions")
            st.markdown(suggestions.ai_suggestions)

        st.divider()
        st.markdown("#### 🗺️ Skill Improvement Roadmap (Recommended Order)")
        if suggestions.roadmap:
            roadmap_rows = [
                {
                    "Order": f"Step {step.step_order}",
                    "Skill": step.skill,
                    "Priority": step.priority,
                    "Resource Type": step.resource_type,
                    "Est. Time": step.estimated_time,
                    "Recommended Resource": step.recommended_resource,
                    "Action Plan": step.action_plan,
                }
                for step in suggestions.roadmap
            ]
            st.dataframe(roadmap_rows, use_container_width=True, hide_index=True)
        else:
            st.success("All target role skills are covered! Focus on deepening project metrics and system design.")

        st.divider()
        d1, d2 = st.columns(2)
        d1.download_button(
            "⬇️ Download Full Report (Markdown)",
            data=data["md_report"],
            file_name="resume_analysis_report.md",
            mime="text/markdown",
            use_container_width=True,
            key="dl_md_bottom",
        )
        d2.download_button(
            "⬇️ Download Full Report (PDF)",
            data=data["pdf_report"],
            file_name="resume_analysis_report.pdf",
            mime="application/pdf",
            use_container_width=True,
            key="dl_pdf_bottom",
        )


if __name__ == "__main__":
    main()
