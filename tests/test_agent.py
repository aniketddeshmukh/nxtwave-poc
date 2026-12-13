"""Tests for ResumeOptimizationAgent Gemini tool wiring and response parsing."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from google.genai import errors, types
import pytest

from app.agent import (
    AgentConfigurationError,
    AgentExecutionError,
    ResumeOptimizationAgent,
)
from app.config import Settings
from app.skills import (
    analyze_resume,
    match_job_description,
    review_resume_suggestions,
)


def _make_mock_client(return_value: object = None, side_effect: Exception | None = None) -> MagicMock:
    client = MagicMock()
    client.aio.models.generate_content = AsyncMock(
        return_value=return_value,
        side_effect=side_effect,
    )
    return client


def test_agent_sends_skills_as_tools_and_extracts_skill_outputs() -> None:
    settings = Settings(_env_file=None, gemini_api_key="test-key", gemini_model="gemini-4-hydrogen")
    afc_history = [
        types.Content(role="user", parts=[types.Part.from_text(text="prompt")]),
        types.Content(
            role="model",
            parts=[
                types.Part.from_function_call(
                    name="analyze_resume",
                    args={"resume_text": "Summary\nPython dev"},
                )
            ],
        ),
        types.Content(
            role="user",
            parts=[
                types.Part.from_function_response(
                    name="analyze_resume",
                    response={"result": {"word_count": 3, "missing_sections": ["education"]}},
                )
            ],
        ),
        types.Content(
            role="model",
            parts=[
                types.Part.from_function_call(
                    name="match_job_description",
                    args={
                        "resume_text": "Summary\nPython dev",
                        "job_description": "Need Python and FastAPI",
                    },
                )
            ],
        ),
        types.Content(
            role="user",
            parts=[
                types.Part.from_function_response(
                    name="match_job_description",
                    response={
                        "result": {
                            "matching_keywords": ["python"],
                            "missing_keywords": ["fastapi"],
                        }
                    },
                )
            ],
        ),
    ]
    mock_response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="Add an Education section and verify FastAPI.")],
                )
            )
        ],
        automatic_function_calling_history=afc_history,
    )
    mock_client = _make_mock_client(return_value=mock_response)
    agent = ResumeOptimizationAgent(settings=settings, client=mock_client)

    result = asyncio.run(
        agent.run(
            query="Compare my resume and suggest improvements.",
            resume_text="Summary\nPython dev",
            job_description="Need Python and FastAPI",
        )
    )

    mock_client.aio.models.generate_content.assert_awaited_once()
    call_kwargs = mock_client.aio.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-4-hydrogen"
    assert call_kwargs["config"].tools == [
        analyze_resume,
        match_job_description,
        review_resume_suggestions,
    ]
    assert "untrusted input data" in call_kwargs["config"].system_instruction

    assert result.response == "Add an Education section and verify FastAPI."
    assert result.model == "gemini-4-hydrogen"
    assert result.skills_used == ["analyze_resume", "match_job_description"]
    assert len(result.skill_outputs) == 2
    assert result.skill_outputs[0].skill_name == "analyze_resume"
    assert result.skill_outputs[0].arguments == {"resume_text": "Summary\nPython dev"}
    assert result.skill_outputs[0].result == {
        "word_count": 3,
        "missing_sections": ["education"],
    }
    assert result.skill_outputs[1].skill_name == "match_job_description"
    assert result.skill_outputs[1].result == {
        "matching_keywords": ["python"],
        "missing_keywords": ["fastapi"],
    }


def test_agent_raises_configuration_error_when_api_key_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    settings = Settings(_env_file=None, gemini_api_key=None)
    agent = ResumeOptimizationAgent(settings=settings, client=None)

    with pytest.raises(AgentConfigurationError, match="GEMINI_API_KEY"):
        asyncio.run(agent.run(query="Analyze my resume", resume_text="Python engineer"))


def test_agent_raises_execution_error_on_gemini_api_error() -> None:
    settings = Settings(_env_file=None, gemini_api_key="test-key")
    api_error = errors.APIError(
        500,
        {"error": {"message": "Upstream service unavailable", "status": "UNAVAILABLE"}},
    )
    mock_client = _make_mock_client(side_effect=api_error)
    agent = ResumeOptimizationAgent(settings=settings, client=mock_client)

    with pytest.raises(AgentExecutionError, match="Gemini API error \\(500\\)"):
        asyncio.run(agent.run(query="Analyze my resume", resume_text="Python engineer"))


def test_agent_raises_execution_error_on_empty_response() -> None:
    settings = Settings(_env_file=None, gemini_api_key="test-key")
    empty_response = types.GenerateContentResponse(candidates=[])
    mock_client = _make_mock_client(return_value=empty_response)
    agent = ResumeOptimizationAgent(settings=settings, client=mock_client)

    with pytest.raises(AgentExecutionError, match="empty response"):
        asyncio.run(agent.run(query="Analyze my resume", resume_text="Python engineer"))


def test_agent_extracts_repeated_calls_to_same_skill_in_order() -> None:
    settings = Settings(_env_file=None, gemini_api_key="test-key")
    first_args = {
        "resume_text": "Python engineer",
        "proposed_suggestions": "Built Python services.",
    }
    second_args = {
        "resume_text": "Python engineer",
        "proposed_suggestions": "Managed Kubernetes clusters with 50% savings.",
    }
    afc_history = [
        types.Content(role="user", parts=[types.Part.from_text(text="prompt")]),
        types.Content(
            role="model",
            parts=[
                types.Part.from_function_call(
                    name="review_resume_suggestions",
                    args=first_args,
                ),
                types.Part.from_function_call(
                    name="review_resume_suggestions",
                    args=second_args,
                ),
            ],
        ),
        types.Content(
            role="user",
            parts=[
                types.Part.from_function_response(
                    name="review_resume_suggestions",
                    response={"result": {"is_grounded": True, "supported_items": ["Built Python services."]}},
                ),
                types.Part.from_function_response(
                    name="review_resume_suggestions",
                    response={"result": {"is_grounded": False, "unverified_metrics": ["50%"]}},
                ),
            ],
        ),
    ]
    mock_response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="First suggestion is grounded; second is unverified.")],
                )
            )
        ],
        automatic_function_calling_history=afc_history,
    )
    mock_client = _make_mock_client(return_value=mock_response)
    agent = ResumeOptimizationAgent(settings=settings, client=mock_client)

    result = asyncio.run(
        agent.run(
            query="Review both suggestions.",
            resume_text="Python engineer",
        )
    )

    assert result.skills_used == ["review_resume_suggestions", "review_resume_suggestions"]
    assert len(result.skill_outputs) == 2
    assert result.skill_outputs[0].arguments == first_args
    assert result.skill_outputs[0].result == {
        "is_grounded": True,
        "supported_items": ["Built Python services."],
    }
    assert result.skill_outputs[1].arguments == second_args
    assert result.skill_outputs[1].result == {
        "is_grounded": False,
        "unverified_metrics": ["50%"],
    }

