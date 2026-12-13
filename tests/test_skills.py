"""Unit tests for independent pure-Python skills in app/skills.py."""

import pytest

from app.skills import (
    analyze_resume,
    match_job_description,
    review_resume_suggestions,
)


def test_analyze_resume_with_all_core_sections() -> None:
    resume = """
    Summary
    Backend engineer building Python services.
    Experience
    - Built FastAPI services handling 500 req/s.
    Skills
    Python, FastAPI, PostgreSQL
    Education
    B.S. in Computer Science
    """

    result = analyze_resume(resume)

    assert result["sections_present"] == ["summary", "experience", "skills", "education"]
    assert result["missing_sections"] == []
    assert result["word_count"] > 0


def test_analyze_resume_with_missing_sections() -> None:
    resume = """
    Experience
    - Built REST APIs with FastAPI.
    Skills
    Python, FastAPI
    """

    result = analyze_resume(resume)

    assert result["sections_present"] == ["experience", "skills"]
    assert result["missing_sections"] == ["summary", "education"]
    assert any("Add missing core section(s)" in item for item in result["improvement_areas"])


def test_analyze_resume_with_no_bullet_points() -> None:
    resume = """
    Summary
    Python engineer with backend API experience.
    Experience
    Built internal web tools using FastAPI and PostgreSQL.
    Skills
    Python, FastAPI, PostgreSQL
    Education
    B.S. Computer Science
    """

    result = analyze_resume(resume)

    assert result["bullet_count"] == 0
    assert result["quantified_bullets"] == 0
    assert any("Use bullet points" in item for item in result["improvement_areas"])


def test_analyze_resume_with_quantified_achievements() -> None:
    resume = """
    Summary
    Backend developer focused on reliability.
    Experience
    - Reduced API latency by 40% across 12 microservices.
    - Scaled FastAPI endpoints to 50k daily requests with 99.9% uptime.
    Skills
    Python, FastAPI
    Education
    B.S. Computer Science
    """

    result = analyze_resume(resume)

    assert result["bullet_count"] == 2
    assert result["quantified_bullets"] == 2
    assert result["weak_descriptions"] == []


def test_analyze_resume_rejects_blank_input() -> None:
    with pytest.raises(ValueError, match="resume_text"):
        analyze_resume("   ")


def test_match_job_description_with_matching_keywords() -> None:
    resume = """
    Experience
    - Built scalable REST APIs with Python, FastAPI, and PostgreSQL.
    Skills
    Python, FastAPI, PostgreSQL, Docker
    """
    job_description = "Seeking a backend engineer skilled in Python, FastAPI, and PostgreSQL."

    result = match_job_description(resume, job_description)

    assert "python" in result["matching_keywords"]
    assert "fastapi" in result["matching_keywords"]
    assert "postgresql" in result["matching_keywords"]
    assert result["keyword_overlap_percent"] > 0
    assert len(result["relevant_experience"]) >= 1
    assert "FastAPI" in result["relevant_experience"][0]["excerpt"]


def test_match_job_description_with_missing_keywords() -> None:
    resume = "Python developer experienced with FastAPI and SQL."
    job_description = "Must know Python, FastAPI, Kubernetes, and Redis."

    result = match_job_description(resume, job_description)

    assert "kubernetes" in result["missing_keywords"]
    assert "redis" in result["missing_keywords"]
    assert "kubernetes" not in result["matching_keywords"]


def test_match_job_description_with_minimal_and_empty_input() -> None:
    minimal_result = match_job_description("Python developer", "Looking for a Python engineer")

    assert "python" in minimal_result["matching_keywords"]
    assert "engineer" in minimal_result["missing_keywords"]
    assert minimal_result["relevant_experience"] == []

    with pytest.raises(ValueError, match="resume_text"):
        match_job_description("  ", "Python engineer")


def test_review_resume_suggestions_supported_by_resume() -> None:
    resume = """
    Experience
    - Built REST APIs using Python and FastAPI, cutting p95 latency by 25%.
    Skills
    Python, FastAPI, PostgreSQL
    """
    suggestions = "- Built FastAPI REST APIs with Python, cutting latency by 25%."

    result = review_resume_suggestions(resume, suggestions)

    assert result["is_grounded"] is True
    assert result["flagged_items"] == []
    assert result["unverified_metrics"] == []
    assert len(result["supported_items"]) == 1


def test_review_resume_suggestions_flags_new_numerical_metrics() -> None:
    resume = """
    Experience
    - Built REST APIs using Python and FastAPI.
    """
    suggestions = "- Built FastAPI REST APIs, improving throughput by 10x and reducing latency by 45%."

    result = review_resume_suggestions(resume, suggestions)

    assert result["is_grounded"] is False
    assert result["unverified_metrics"] == ["10x", "45%"]
    assert len(result["flagged_items"]) == 1


def test_review_resume_suggestions_flags_absent_skills_or_keywords() -> None:
    resume = """
    Experience
    - Built REST APIs with Python and FastAPI.
    """
    suggestions = "- Deployed Kubernetes clusters and Terraform pipelines."

    result = review_resume_suggestions(resume, suggestions)

    assert result["is_grounded"] is False
    assert len(result["flagged_items"]) == 1
    flagged_terms = result["flagged_items"][0]["unverified_terms"]
    assert "kubernetes" in flagged_terms
    assert "terraform" in flagged_terms

