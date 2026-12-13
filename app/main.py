"""FastAPI application exposing the ResuMatch Resume Optimization Agent."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging

from fastapi import Depends, FastAPI, HTTPException, Request, status
from google import genai

from app.agent import (
    AgentConfigurationError,
    AgentExecutionError,
    ResumeOptimizationAgent,
)
from app.config import Settings, get_settings
from app.schemas import AgentExecuteRequest, AgentExecuteResponse, HealthResponse

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage shared Gemini client lifecycle across application startup and shutdown."""
    settings = get_settings()
    client: genai.Client | None = None
    if settings.gemini_api_key:
        client = genai.Client(api_key=settings.gemini_api_key)
    app.state.genai_client = client
    try:
        yield
    finally:
        if client is not None:
            await client.aio.aclose()
            client.close()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    return FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Single Gemini-powered Resume Optimization Agent with Python tool calling.",
        lifespan=lifespan,
    )


app = create_app()


def get_agent(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> ResumeOptimizationAgent:
    """Provide a ResumeOptimizationAgent instance using injected settings and client."""
    client = getattr(request.app.state, "genai_client", None)
    return ResumeOptimizationAgent(settings=settings, client=client)


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return service health status and non-sensitive configuration metadata."""
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        gemini_configured=settings.gemini_api_key is not None,
        model=settings.gemini_model,
    )


@app.post(
    "/api/v1/agent/execute",
    response_model=AgentExecuteResponse,
    tags=["agent"],
)
async def execute_agent(
    payload: AgentExecuteRequest,
    agent: ResumeOptimizationAgent = Depends(get_agent),
) -> AgentExecuteResponse:
    """Execute the Resume Optimization Agent for a user query, resume, and job description."""
    try:
        return await agent.run(
            query=payload.query,
            resume_text=payload.resume_text,
            job_description=payload.job_description,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except AgentConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except AgentExecutionError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Unhandled error in /api/v1/agent/execute.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error.",
        ) from exc

