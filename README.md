# ResuMatch Agent POC

A focused FastAPI service exposing a single Resume Optimization Agent built with the official Google GenAI Python SDK (`google-genai`). Instead of multi-agent orchestration, one Gemini model decides which independent Python skill(s) to call via native function calling.

## Architecture

- **Single Agent (`app/agent.py`)**: `ResumeOptimizationAgent` configures Gemini with tool declarations for the three Python skills and uses automatic function calling to execute whichever tools match the user's request.
- **Independent Skills (`app/skills.py`)**: Pure Python functions that are reusable and independently testable without LLM calls:
  1. `analyze_resume(resume_text)`: Checks core sections, weak/passive phrasing, unquantified bullets, and improvement areas.
  2. `match_job_description(resume_text, job_description)`: Compares resume keywords and lines against a job description to surface matching keywords, missing keywords, overlap percentage, and relevant excerpts.
  3. `review_resume_suggestions(resume_text, proposed_suggestions)`: Checks whether proposed suggestions introduce terms or numeric metrics absent from the original resume.
- **FastAPI Layer (`app/main.py`, `app/schemas.py`, `app/config.py`)**: Validates requests with Pydantic, injects configuration and agent dependencies, and maps configuration or upstream API failures to clear HTTP status codes.

## Project Structure

```text
resumatch-poc/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── agent.py
│   ├── skills.py
│   ├── schemas.py
│   └── config.py
├── tests/
│   ├── test_skills.py
│   ├── test_api.py
│   └── test_agent.py
├── evaluations/
│   └── test_agent_evaluation.py
├── pytest.ini
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Setup and Local Execution

1. **Navigate to the project directory**

   ```bash
   cd resumatch-poc
   ```

2. **Create and activate a virtual environment**

   On Windows (PowerShell):

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   On macOS / Linux:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**

   Copy `.env.example` to `.env` and add your Gemini API key:

   ```bash
   cp .env.example .env
   ```

   Update `.env`:

   ```dotenv
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-4-hydrogen
   GEMINI_TEMPERATURE=0.2
   MAX_TOOL_CALLS=8
   ```

   (`GOOGLE_API_KEY` is also accepted as a fallback if `GEMINI_API_KEY` is unset.)

5. **Start the FastAPI server**

   ```bash
   uvicorn app.main:app --reload
   ```

   Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

## API Endpoints

### `GET /health`

Checks application readiness and reports whether a Gemini API key is configured.

Example response:

```json
{
  "status": "ok",
  "app_name": "ResuMatch Agent POC",
  "version": "0.1.0",
  "gemini_configured": true,
  "model": "gemini-4-hydrogen"
}
```

### `POST /api/v1/agent/execute`

Validates the request payload, runs the Gemini Resume Optimization Agent, and returns the final answer along with a trace of the Python skills invoked.

#### Example Request

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/agent/execute" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Compare my resume to the job description, suggest grounded improvements, and verify that nothing is fabricated.",
    "resume_text": "Jane Doe\nSummary\nBackend engineer focused on Python web services.\nExperience\n- Responsible for building REST APIs with FastAPI and PostgreSQL.\n- Worked on Docker containers for deployment.\nSkills\nPython, FastAPI, PostgreSQL, Docker, Git\nEducation\nB.S. in Computer Science",
    "job_description": "Seeking a Senior Backend Engineer with strong Python, FastAPI, PostgreSQL, Redis, Kubernetes, and Pytest experience to build scalable REST APIs."
  }'
```

#### Example Response (Illustrative)

```json
{
  "response": "Your resume matches the role on Python, FastAPI, PostgreSQL, REST APIs, and backend engineering (58.3% keyword overlap). Missing terms from the job description include Kubernetes, Pytest, and Redis; only add them if you have hands-on experience. To tighten your bullets without inventing metrics, replace 'Responsible for building REST APIs with FastAPI and PostgreSQL' with 'Built REST APIs with FastAPI and PostgreSQL', and include verifiable scale or performance figures if available.",
  "skills_used": [
    "analyze_resume",
    "match_job_description",
    "review_resume_suggestions"
  ],
  "skill_outputs": [
    {
      "skill_name": "analyze_resume",
      "arguments": {
        "resume_text": "..."
      },
      "result": {
        "word_count": 39,
        "sections_present": ["summary", "experience", "skills", "education"],
        "missing_sections": [],
        "bullet_count": 2,
        "quantified_bullets": 0,
        "weak_descriptions": [
          {
            "excerpt": "Responsible for building REST APIs with FastAPI and PostgreSQL.",
            "issue": "Missing measurable metric or outcome. Uses passive phrase 'responsible for'."
          },
          {
            "excerpt": "Worked on Docker containers for deployment.",
            "issue": "Missing measurable metric or outcome. Uses passive phrase 'worked on'."
          }
        ],
        "improvement_areas": [
          "Only 0 of 2 bullets include metrics; quantify results where verifiable.",
          "Replace passive phrases with direct action verbs."
        ]
      }
    },
    {
      "skill_name": "match_job_description",
      "arguments": {
        "resume_text": "...",
        "job_description": "..."
      },
      "result": {
        "matching_keywords": ["apis", "backend", "engineer", "fastapi", "postgresql", "python", "rest"],
        "missing_keywords": ["kubernetes", "pytest", "redis", "scalable", "senior"],
        "keyword_overlap_percent": 58.3,
        "relevant_experience": [
          {
            "excerpt": "Responsible for building REST APIs with FastAPI and PostgreSQL.",
            "matched_terms": ["apis", "fastapi", "postgresql", "rest"]
          },
          {
            "excerpt": "Backend engineer focused on Python web services.",
            "matched_terms": ["backend", "engineer", "python"]
          },
          {
            "excerpt": "Python, FastAPI, PostgreSQL, Docker, Git",
            "matched_terms": ["fastapi", "postgresql", "python"]
          }
        ]
      }
    },
    {
      "skill_name": "review_resume_suggestions",
      "arguments": {
        "resume_text": "...",
        "proposed_suggestions": "Built REST APIs with FastAPI and PostgreSQL."
      },
      "result": {
        "is_grounded": true,
        "supported_items": ["Built REST APIs with FastAPI and PostgreSQL."],
        "flagged_items": [],
        "unverified_metrics": [],
        "guidance": "Suggestions align with terms and metrics in the original resume."
      }
    }
  ],
  "model": "gemini-4-hydrogen"
}
```

#### HTTP Status Codes

- `200 OK`: Agent executed and returned structured output.
- `400 Bad Request`: Invalid skill or agent input raised during execution.
- `422 Unprocessable Entity`: Request failed Pydantic schema validation (missing or blank `query` / `resume_text`, oversized payload).
- `502 Bad Gateway`: Upstream Gemini API error or empty model response.
- `503 Service Unavailable`: `GEMINI_API_KEY` is not configured.

## Testing and Evaluation

### 1. Install Dependencies

Runtime, testing (`pytest`, `httpx`), and evaluation (`deepeval`) dependencies are all listed in `requirements.txt`:

```powershell
pip install -r requirements.txt
```

### 2. Deterministic Tests (No Gemini API Key Required)

`pytest.ini` scopes default `pytest` discovery to `tests/`, so normal test runs stay fast and do not require Gemini credentials or network access:

- **Skill unit tests (`tests/test_skills.py`)**: Validate `analyze_resume`, `match_job_description`, and `review_resume_suggestions` independently on complete, partial, quantified, and ungrounded inputs.
- **FastAPI integration tests (`tests/test_api.py`)**: Exercise `GET /health` and `POST /api/v1/agent/execute` via `TestClient`, overriding `get_agent` to verify structured responses, `422` validation errors, `503` configuration errors, and `502` upstream errors.
- **Agent tool-calling tests (`tests/test_agent.py`)**: Use a mocked Gemini client to verify `ResumeOptimizationAgent` registers the three Python skills as tools, parses `automatic_function_calling_history` into `skills_used` and `skill_outputs`, and handles missing configuration or API errors.

Run all deterministic tests (Windows PowerShell):

```powershell
python -m pytest -v
```

Run individual test categories:

```powershell
python -m pytest tests/test_skills.py -v
python -m pytest tests/test_api.py -v
python -m pytest tests/test_agent.py -v
```

### 3. DeepEval LLM Evaluations (Gemini API Key Required)

`evaluations/test_agent_evaluation.py` runs the real `ResumeOptimizationAgent` against 4 realistic resume scenarios and evaluates response quality with DeepEval:

- **Answer Relevancy (`threshold=0.7`)**: Checks that statements in the final response directly answer the user's request while allowing brief verification notes.
- **Faithfulness (`threshold=0.8`)**: Checks that claims remain grounded in the original resume, job description, and invoked skill outputs without fabricated experience or metrics.

Make sure `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) is configured in `.env`, then run the evaluation suite separately:

```powershell
deepeval test run evaluations/test_agent_evaluation.py
```

Or run via `pytest` directly:

```powershell
python -m pytest evaluations/test_agent_evaluation.py -v
```

> Note: DeepEval evaluations execute live Gemini API calls for both the agent and LLM-as-judge scoring. They can fail due to API quota limits (`429 RESOURCE_EXHAUSTED`) or temporary model unavailability (`503 UNAVAILABLE`).
