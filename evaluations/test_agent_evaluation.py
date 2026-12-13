"""Live LLM evaluation suite using DeepEval for the Resume Optimization Agent.

This suite runs separately from deterministic pytest unit/integration tests and
requires valid Gemini API credentials (GEMINI_API_KEY or GOOGLE_API_KEY).
"""

import asyncio
import json

from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase
import pytest

from app.agent import ResumeOptimizationAgent
from app.config import Settings

# Thresholds balance strict grounding with natural phrasing:
# - Answer Relevancy >= 0.7 ensures most statements directly address the query
#   while allowing brief candidate-verification notes.
# - Faithfulness >= 0.8 enforces factual adherence to the resume, JD, and skill outputs.
ANSWER_RELEVANCY_THRESHOLD = 0.7
FAITHFULNESS_THRESHOLD = 0.8


EVAL_CASES = [
    {
        "name": "resume_analysis_only",
        "query": "Analyze my resume and identify missing sections, weak bullet descriptions, and areas to improve.",
        "resume_text": (
            "Alex Rivera\n"
            "Experience\n"
            "- Responsible for maintaining Django REST APIs.\n"
            "- Worked on PostgreSQL database queries.\n"
            "Skills\n"
            "Python, Django, PostgreSQL, Git"
        ),
        "job_description": "",
    },
    {
        "name": "job_description_matching",
        "query": "Compare my resume against this job description and list matching skills, missing skills, and relevant experience.",
        "resume_text": (
            "Jane Doe\n"
            "Summary\n"
            "Backend engineer building Python web services.\n"
            "Experience\n"
            "- Built FastAPI REST APIs backed by PostgreSQL serving 200 req/s.\n"
            "- Packaged services with Docker and GitHub Actions.\n"
            "Skills\n"
            "Python, FastAPI, PostgreSQL, Docker, Git\n"
            "Education\n"
            "B.S. in Computer Science"
        ),
        "job_description": (
            "Seeking a Senior Backend Engineer with strong Python, FastAPI, "
            "PostgreSQL, Redis, Kubernetes, and Pytest experience."
        ),
    },
    {
        "name": "grounded_tailoring_recommendations",
        "query": (
            "Suggest concrete improvements for my resume tailored to this job description, "
            "and verify that every suggestion stays faithful to my original resume."
        ),
        "resume_text": (
            "Sam Patel\n"
            "Summary\n"
            "Data engineer focused on batch ETL workflows.\n"
            "Experience\n"
            "- Built daily Python and SQL ETL jobs orchestrated with Airflow.\n"
            "- Maintained PostgreSQL reporting tables for analytics teams.\n"
            "Skills\n"
            "Python, SQL, Airflow, PostgreSQL\n"
            "Education\n"
            "B.S. in Information Systems"
        ),
        "job_description": (
            "Data Platform Engineer needed with experience in Python, SQL, "
            "Airflow, Snowflake, and Kubernetes."
        ),
    },
    {
        "name": "review_unverified_suggestion_claim",
        "query": (
            "Review whether this proposed bullet is supported by my original resume: "
            "'Architected Kubernetes clusters serving 10M users and cut cloud spend by 45%.'"
        ),
        "resume_text": (
            "Jordan Lee\n"
            "Summary\n"
            "Software engineer specializing in backend APIs.\n"
            "Experience\n"
            "- Built internal FastAPI endpoints and PostgreSQL schemas.\n"
            "Skills\n"
            "Python, FastAPI, PostgreSQL, Git\n"
            "Education\n"
            "B.S. in Software Engineering"
        ),
        "job_description": "",
    },
]


@pytest.mark.parametrize("case", EVAL_CASES, ids=[c["name"] for c in EVAL_CASES])
def test_agent_response_relevancy_and_faithfulness(case: dict[str, str]) -> None:
    """Evaluate live ResumeOptimizationAgent responses with DeepEval metrics."""
    settings = Settings()
    if not settings.gemini_api_key:
        pytest.skip("GEMINI_API_KEY is required to run live DeepEval LLM evaluations.")

    agent = ResumeOptimizationAgent(settings=settings)
    result = asyncio.run(
        agent.run(
            query=case["query"],
            resume_text=case["resume_text"],
            job_description=case["job_description"],
        )
    )

    retrieval_context = [f"Original Resume:\n{case['resume_text']}"]
    if case["job_description"]:
        retrieval_context.append(f"Job Description:\n{case['job_description']}")
    for record in result.skill_outputs:
        retrieval_context.append(
            f"Tool {record.skill_name} output:\n{json.dumps(record.result)}"
        )

    judge_model = GeminiModel(
        model=settings.gemini_model,
        api_key=settings.gemini_api_key,
        temperature=0.0,
    )
    metrics = [
        AnswerRelevancyMetric(
            threshold=ANSWER_RELEVANCY_THRESHOLD,
            model=judge_model,
            async_mode=False,
        ),
        FaithfulnessMetric(
            threshold=FAITHFULNESS_THRESHOLD,
            model=judge_model,
            async_mode=False,
        ),
    ]
    test_case = LLMTestCase(
        input=case["query"],
        actual_output=result.response,
        retrieval_context=retrieval_context,
    )

    assert_test(test_case, metrics, run_async=False)

