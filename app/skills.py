"""Independent, pure-Python skills exposed to the Gemini Resume Optimization Agent."""

import re
from typing import Any

_CORE_SECTIONS = ("summary", "experience", "skills", "education")
_WEAK_PHRASES = (
    "responsible for",
    "worked on",
    "helped with",
    "assisted with",
    "duties included",
)
_COMMON_STOPWORDS = frozenset(
    {
        "about", "and", "are", "build", "building", "candidate", "experience",
        "for", "from", "have", "into", "job", "looking", "our", "role",
        "seeking", "skills", "strong", "team", "that", "the", "this",
        "using", "will", "with", "work", "years", "you", "your",
    }
)
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+#.-]*")
_NUMBER_RE = re.compile(r"\$?\d+(?:[.,]\d+)?[%xX+]?")


def _require_text(value: str, name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must not be empty.")
    return cleaned


def _extract_keywords(text: str) -> set[str]:
    words = {w.lower().strip(".,;:") for w in _WORD_RE.findall(text)}
    return {w for w in words if len(w) >= 3 and w not in _COMMON_STOPWORDS}


def analyze_resume(resume_text: str) -> dict[str, Any]:
    """Analyze a resume for missing sections, weak descriptions, and improvement areas.

    Args:
        resume_text: Candidate resume text to evaluate.

    Returns:
        Summary of detected sections, weak bullet descriptions, and improvement areas.
    """
    text = _require_text(resume_text, "resume_text")
    lowered_text = text.lower()

    sections_present = [sec for sec in _CORE_SECTIONS if sec in lowered_text]
    missing_sections = [sec for sec in _CORE_SECTIONS if sec not in sections_present]

    weak_descriptions: list[dict[str, str]] = []
    bullet_count = 0
    quantified_bullets = 0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        is_bullet = line.startswith(("-", "*", "•"))
        clean_line = line.lstrip("-*• ").strip()
        lowered_line = clean_line.lower()
        reasons: list[str] = []

        if is_bullet:
            bullet_count += 1
            if _NUMBER_RE.search(clean_line):
                quantified_bullets += 1
            else:
                reasons.append("Missing measurable metric or outcome.")

        matched_phrase = next((p for p in _WEAK_PHRASES if p in lowered_line), None)
        if matched_phrase:
            reasons.append(f"Uses passive phrase '{matched_phrase}'.")

        if reasons:
            weak_descriptions.append({"excerpt": clean_line, "issue": " ".join(reasons)})

    improvement_areas: list[str] = []
    if missing_sections:
        improvement_areas.append(f"Add missing core section(s): {', '.join(missing_sections)}.")
    if bullet_count == 0:
        improvement_areas.append("Use bullet points to highlight experience and key achievements.")
    elif quantified_bullets < bullet_count / 2:
        improvement_areas.append(
            f"Only {quantified_bullets} of {bullet_count} bullets include metrics; quantify results where verifiable."
        )
    if any("passive phrase" in item["issue"] for item in weak_descriptions):
        improvement_areas.append("Replace passive phrases with direct action verbs.")

    return {
        "word_count": len(text.split()),
        "sections_present": sections_present,
        "missing_sections": missing_sections,
        "bullet_count": bullet_count,
        "quantified_bullets": quantified_bullets,
        "weak_descriptions": weak_descriptions[:8],
        "improvement_areas": improvement_areas,
    }


def match_job_description(resume_text: str, job_description: str) -> dict[str, Any]:
    """Compare a resume against a job description to identify skill gaps and relevant lines.

    Args:
        resume_text: Candidate resume text.
        job_description: Target job description text.

    Returns:
        Matching keywords, missing job-description keywords, overlap ratio,
        and relevant resume excerpts.
    """
    resume = _require_text(resume_text, "resume_text")
    jd = _require_text(job_description, "job_description")

    resume_keywords = _extract_keywords(resume)
    jd_keywords = _extract_keywords(jd)

    matching_keywords = sorted(resume_keywords & jd_keywords)
    missing_keywords = sorted(jd_keywords - resume_keywords)
    overlap_percent = (
        round((len(matching_keywords) / len(jd_keywords)) * 100, 1) if jd_keywords else 0.0
    )

    scored_lines: list[tuple[int, str, list[str]]] = []
    for raw_line in resume.splitlines():
        line = raw_line.strip().lstrip("-*• ")
        if len(line.split()) < 4:
            continue
        overlap = sorted(_extract_keywords(line) & jd_keywords)
        if overlap:
            scored_lines.append((len(overlap), line, overlap))

    scored_lines.sort(key=lambda item: item[0], reverse=True)
    relevant_experience = [
        {"excerpt": line, "matched_terms": terms}
        for _, line, terms in scored_lines[:5]
    ]

    return {
        "matching_keywords": matching_keywords,
        "missing_keywords": missing_keywords,
        "keyword_overlap_percent": overlap_percent,
        "relevant_experience": relevant_experience,
    }


def review_resume_suggestions(resume_text: str, proposed_suggestions: str) -> dict[str, Any]:
    """Check whether proposed resume improvements are grounded in the original resume.

    Args:
        resume_text: Original resume text serving as ground truth.
        proposed_suggestions: Suggested edits or claims to check against the resume.

    Returns:
        Review results identifying supported suggestions and unverified terms or metrics.
    """
    resume = _require_text(resume_text, "resume_text")
    suggestions = _require_text(proposed_suggestions, "proposed_suggestions")

    resume_keywords = _extract_keywords(resume)
    resume_numbers = {num.lower() for num in _NUMBER_RE.findall(resume)}

    supported_items: list[str] = []
    flagged_items: list[dict[str, Any]] = []
    all_unverified_metrics: set[str] = set()

    for raw_line in suggestions.splitlines():
        item = raw_line.strip().lstrip("-*• ")
        if not item:
            continue

        item_keywords = _extract_keywords(item)
        unverified_terms = sorted(item_keywords - resume_keywords)
        unverified_metrics = sorted(
            num for num in _NUMBER_RE.findall(item) if num.lower() not in resume_numbers
        )
        all_unverified_metrics.update(unverified_metrics)

        if unverified_metrics or (
            item_keywords and len(unverified_terms) / len(item_keywords) > 0.5
        ):
            flagged_items.append(
                {
                    "suggestion": item,
                    "unverified_terms": unverified_terms,
                    "unverified_metrics": unverified_metrics,
                }
            )
        else:
            supported_items.append(item)

    is_grounded = not flagged_items
    guidance = (
        "Suggestions align with terms and metrics in the original resume."
        if is_grounded
        else "Flagged items introduce terms or metrics absent from the original resume; verify with the candidate before claiming them."
    )

    return {
        "is_grounded": is_grounded,
        "supported_items": supported_items,
        "flagged_items": flagged_items,
        "unverified_metrics": sorted(all_unverified_metrics),
        "guidance": guidance,
    }
