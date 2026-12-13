"""Pydantic request and response schemas for the ResuMatch API."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AgentExecuteRequest(BaseModel):
    """Payload for executing the Resume Optimization Agent."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="User instruction telling the agent what to evaluate or optimize.",
    )
    resume_text: str = Field(
        ...,
        min_length=1,
        max_length=50000,
        description="Candidate resume content as plain text.",
    )
    job_description: str = Field(
        default="",
        max_length=50000,
        description="Target job description text (optional for resume-only analysis).",
    )


class SkillCallRecord(BaseModel):
    """Trace of a single Python skill invocation triggered by Gemini."""

    skill_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)


class AgentExecuteResponse(BaseModel):
    """Structured response returned by the Resume Optimization Agent endpoint."""

    response: str = Field(..., description="Final natural-language guidance from the agent.")
    skills_used: list[str] = Field(
        default_factory=list,
        description="Ordered list of skill names invoked during this request.",
    )
    skill_outputs: list[SkillCallRecord] = Field(
        default_factory=list,
        description="Detailed inputs and outputs for each invoked skill.",
    )
    model: str = Field(..., description="Gemini model identifier used to run the request.")


class HealthResponse(BaseModel):
    """Application health check response."""

    status: str
    app_name: str
    version: str
    gemini_configured: bool
    model: str

