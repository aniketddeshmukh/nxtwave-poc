"""Integration tests for FastAPI endpoints using TestClient and dependency overrides."""

from typing import Any

from fastapi.testclient import TestClient

from app.agent import AgentConfigurationError, AgentExecutionError
from app.main import app, get_agent
from app.schemas import AgentExecuteResponse, SkillCallRecord


class FakeAgent:
    """Simple test double replacing ResumeOptimizationAgent via dependency override."""

    def __init__(
        self,
        response: AgentExecuteResponse | None = None,
        error: Exception | None = None,
    ) -> None:
        self._response = response
        self._error = error
        self.calls: list[dict[str, str]] = []

    async def run(
        self,
        query: str,
        resume_text: str,
        job_description: str = "",
    ) -> AgentExecuteResponse:
        self.calls.append(
            {
                "query": query,
                "resume_text": resume_text,
                "job_description": job_description,
            }
        )
        if self._error is not None:
            raise self._error
        assert self._response is not None
        return self._response


def test_health_endpoint_returns_expected_metadata() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    assert body["status"] == "ok"
    assert body["app_name"] == "ResuMatch Agent POC"
    assert body["version"] == "0.1.0"
    assert isinstance(body["gemini_configured"], bool)
    assert isinstance(body["model"], str) and body["model"]


def test_execute_agent_valid_request_returns_structured_response() -> None:
    expected = AgentExecuteResponse(
        response="Your resume matches Python and FastAPI; consider highlighting Docker.",
        skills_used=["analyze_resume", "match_job_description"],
        skill_outputs=[
            SkillCallRecord(
                skill_name="analyze_resume",
                arguments={"resume_text": "Python developer"},
                result={"word_count": 2},
            )
        ],
        model="gemini-4-hydrogen",
    )
    fake_agent = FakeAgent(response=expected)
    app.dependency_overrides[get_agent] = lambda: fake_agent

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/agent/execute",
                json={
                    "query": "  Analyze my resume  ",
                    "resume_text": "Python developer",
                    "job_description": "Seeking Python engineer",
                },
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == expected.model_dump()
    assert fake_agent.calls == [
        {
            "query": "Analyze my resume",
            "resume_text": "Python developer",
            "job_description": "Seeking Python engineer",
        }
    ]


def test_execute_agent_missing_required_fields_returns_422() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/agent/execute",
            json={"query": "Analyze my resume"},
        )

    assert response.status_code == 422


def test_execute_agent_whitespace_query_returns_422() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/agent/execute",
            json={
                "query": "   \t\n  ",
                "resume_text": "Python developer",
            },
        )

    assert response.status_code == 422


def test_execute_agent_configuration_error_returns_503() -> None:
    fake_agent = FakeAgent(error=AgentConfigurationError("GEMINI_API_KEY is missing."))
    app.dependency_overrides[get_agent] = lambda: fake_agent

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/agent/execute",
                json={"query": "Analyze my resume", "resume_text": "Python developer"},
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    assert response.json()["detail"] == "GEMINI_API_KEY is missing."


def test_execute_agent_execution_error_returns_502() -> None:
    fake_agent = FakeAgent(error=AgentExecutionError("Gemini upstream failure."))
    app.dependency_overrides[get_agent] = lambda: fake_agent

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/agent/execute",
                json={"query": "Analyze my resume", "resume_text": "Python developer"},
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 502
    assert response.json()["detail"] == "Gemini upstream failure."

