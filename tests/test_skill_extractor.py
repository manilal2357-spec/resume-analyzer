"""Unit tests for skill taxonomy and skill extraction logic."""

from src.skill_extractor import extract_skills, load_skills_taxonomy


def test_taxonomy_has_at_least_300_skills():
    taxonomy = load_skills_taxonomy()
    skills = taxonomy.get("skills", [])
    assert len(skills) >= 300


def test_alias_and_case_resolution():
    text = (
        "Experienced in python, js, ts, ML, dl, k8s, postgres, and sklearn. "
        "Built RESTful APIs with FastAPI and ReactJS."
    )
    res = extract_skills(text)
    found = set(res.all_skills)

    assert "Python" in found
    assert "JavaScript" in found
    assert "TypeScript" in found
    assert "Machine Learning" in found
    assert "Deep Learning" in found
    assert "Kubernetes" in found
    assert "PostgreSQL" in found
    assert "scikit-learn" in found
    assert "REST API" in found
    assert "FastAPI" in found
    assert "React" in found


def test_plural_and_boundary_safety():
    # Ensure lowercase 'go' in normal English does NOT match 'Go', while 'Go' / 'Golang' does
    prose = "I want to go to the store and see grade c results."
    res_prose = extract_skills(prose)
    assert "Go" not in res_prose.all_skills
    assert "C" not in res_prose.all_skills

    tech = "Skills: C, C++, Go, R, Microservices, Databases, LLMs"
    res_tech = extract_skills(tech)
    found = set(res_tech.all_skills)
    assert {"C", "C++", "Go", "R", "Microservices", "Large Language Models"}.issubset(found)


def test_empty_text_returns_empty():
    res = extract_skills("   ")
    assert res.all_skills == []
    assert res.skills_by_category == {}
