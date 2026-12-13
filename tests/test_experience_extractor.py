"""Unit tests for experience, date range, education, and section extraction."""

from datetime import date

from src.experience_extractor import extract_experience_profile, parse_date_range_months
from src.section_detector import detect_sections
from src.text_cleaner import clean_resume_text, extract_bullet_lines


def test_date_range_parsing():
    parsed = parse_date_range_months("Jun 2022", "Aug 2023")
    assert parsed is not None
    _, _, months = parsed
    assert months == 15  # Jun 2022 .. Aug 2023 inclusive

    present_parsed = parse_date_range_months("Jan 2024", "Present", ref_date=date(2025, 1, 1))
    assert present_parsed is not None
    assert present_parsed[2] == 13


def test_overlapping_experience_intervals_not_double_counted():
    raw_resume = """
    Aarav Patel
    aarav@example.com | +1 650-555-0100 | github.com/aarav

    EXPERIENCE
    ML Intern | Acme AI | Jan 2024 - Dec 2024
    • Built PyTorch models reducing latency by 30%.

    Research Assistant | Campus Lab | Jun 2024 - Dec 2024
    • Cleaned 500k records using Pandas.

    EDUCATION
    M.S. in Computer Science, State University, 2025

    PROJECTS
    Resume Analyzer | Python, Streamlit
    • Built interactive NLP dashboard.

    SKILLS
    Python, PyTorch, Pandas, Docker
    """
    bullets = extract_bullet_lines(raw_resume)
    assert len(bullets) == 3

    cleaned = clean_resume_text(raw_resume)
    sections = detect_sections(cleaned)
    assert "experience" in sections.found_sections
    assert "education" in sections.found_sections
    assert "projects" in sections.found_sections
    assert "skills" in sections.found_sections

    profile = extract_experience_profile(cleaned, sections.sections, ref_date=date(2025, 1, 1))
    # Jan 2024 - Dec 2024 (12 months) merged with Jun 2024 - Dec 2024 = 12 months = 1.0 years
    assert profile.total_months == 12
    assert profile.total_years == 1.0
    assert profile.project_count >= 1
    assert len(profile.education) == 1
    assert profile.contact.email == "aarav@example.com"
    assert profile.contact.github == "github.com/aarav"
