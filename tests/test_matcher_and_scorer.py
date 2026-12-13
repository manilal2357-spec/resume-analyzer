"""Unit tests for JD analysis, weighted scoring, career recommender, scorer, and PDF checks."""

import pytest

from src.career_recommender import recommend_careers
from src.experience_extractor import ContactInfo, ExperienceProfile
from src.jd_analyzer import analyze_custom_jd, analyze_predefined_role, load_jobs_catalog
from src.matcher import compute_skill_match_score, match_resume_to_jd, score_to_label
from src.pdf_parser import PDFValidationError, extract_text_from_pdf, validate_pdf_bytes
from src.report_generator import generate_markdown_report, generate_pdf_report
from src.resume_scorer import score_resume_quality
from src.section_detector import detect_sections
from src.skill_extractor import extract_skills
from src.suggestions import generate_improvement_suggestions


def test_score_labels():
    assert score_to_label(0.0) == "Poor"
    assert score_to_label(39.9) == "Poor"
    assert score_to_label(40.0) == "Fair"
    assert score_to_label(59.9) == "Fair"
    assert score_to_label(60.0) == "Good"
    assert score_to_label(79.9) == "Good"
    assert score_to_label(80.0) == "Excellent"
    assert score_to_label(95.0) == "Excellent"


def test_weighted_skill_match_math():
    resume_skills = ["Python", "SQL", "Docker"]
    required = ["Python", "SQL", "FastAPI", "Kubernetes"]  # 2 of 4 matched
    preferred = ["Docker", "AWS"]  # 1 of 2 matched at 0.5 weight

    score, m_req, m_pref, miss_req, miss_pref = compute_skill_match_score(
        resume_skills, required, preferred
    )
    # Numerator = 2 + 0.5*1 = 2.5 ; Denominator = 4 + 0.5*2 = 5.0 -> 0.5
    assert score == pytest.approx(0.5)
    assert set(m_req) == {"Python", "SQL"}
    assert set(m_pref) == {"Docker"}
    assert set(miss_req) == {"FastAPI", "Kubernetes"}
    assert set(miss_pref) == {"AWS"}


def test_empty_jd_raises_value_error():
    with pytest.raises(ValueError):
        analyze_custom_jd("   ")


def test_pdf_validation_edge_cases():
    with pytest.raises(PDFValidationError):
        validate_pdf_bytes(b"%PDF-1.4...", filename="resume.docx")
    with pytest.raises(PDFValidationError):
        validate_pdf_bytes(b"", filename="empty.pdf")
    with pytest.raises(PDFValidationError):
        validate_pdf_bytes(b"not a pdf", filename="fake.pdf")
    with pytest.raises(PDFValidationError):
        validate_pdf_bytes(b"%PDF-1.4" + b"0" * (5 * 1024 * 1024 + 10), filename="big.pdf")


def test_end_to_end_matching_careers_and_quality():
    resume_text = (
        "SUMMARY\nML Engineer student focused on Python and NLP.\n\n"
        "EDUCATION\nM.S. in Computer Science, Tech University, 2025\n\n"
        "SKILLS\nPython, PyTorch, scikit-learn, NLP, FastAPI, Docker, SQL, Git\n\n"
        "EXPERIENCE\nML Intern | AI Corp | Jun 2024 - Aug 2024\n"
        "Built RAG pipelines with FastAPI reducing latency by 40%.\n\n"
        "PROJECTS\nSemantic Matcher | Python, Docker\n"
        "Deployed REST API serving 500 requests/sec.\n"
    )
    sections = detect_sections(resume_text)
    skills = extract_skills(resume_text)
    exp = ExperienceProfile(
        total_years=0.3,
        total_months=3,
        job_titles=["ML Intern"],
        companies=["AI Corp"],
        project_count=1,
        contact=ContactInfo(email="a@b.com", phone="1234567890", github="github.com/u"),
    )

    roles = load_jobs_catalog()
    assert len(roles) >= 10
    ml_role = next(r for r in roles if r["id"] == "ml_engineer")
    jd = analyze_predefined_role(ml_role)

    match = match_resume_to_jd(resume_text, skills, exp, jd, embedder=None)
    assert 0.0 <= match.overall_score <= 100.0
    assert "Python" in match.matched_skills

    careers = recommend_careers(resume_text, skills, exp, embedder=None, top_k=5)
    assert len(careers) == 5
    assert careers[0].match_score >= careers[-1].match_score

    quality = score_resume_quality(
        cleaned_text=resume_text,
        raw_bullets=["Built RAG pipelines with FastAPI reducing latency by 40%."],
        sections=sections,
        skills=skills,
        exp_profile=exp,
    )
    assert 0.0 <= quality.overall_score <= 100.0

    suggestions = generate_improvement_suggestions(
        resume_text, jd, match, quality, use_ai=False
    )
    assert suggestions.ai_provider == "Offline Rule-Based Engine"
    assert len(suggestions.rule_based_tips) >= 1

    md_report = generate_markdown_report(jd, skills, exp, match, quality, careers, suggestions)
    assert "# AI-Powered Resume Analysis & Career Report" in md_report

    pdf_bytes = generate_pdf_report(jd, skills, exp, match, quality, careers, suggestions)
    assert pdf_bytes.startswith(b"%PDF-")
