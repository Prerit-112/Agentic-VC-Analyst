"""Tool implementations backing the MCP server."""

from __future__ import annotations

import os
from typing import Any, Callable

from pydantic import BaseModel, Field

from logging_setup import get_logger
from pydantic_models import (
    CompetitorProfile,
    DifferentiationMatrix,
    InvestorMemo,
    RiskMatrix,
    SWOTAnalysis,
)

logger = get_logger(__name__)

# ── Input / output wrappers (MCP JSON) ──────────────────────────────────────


class SearchWebInput(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=10)


class SearchResultItem(BaseModel):
    title: str
    url: str
    snippet: str


class SearchWebOutput(BaseModel):
    results: list[SearchResultItem]


class ExtractCompetitorInput(BaseModel):
    name: str
    hint: str = ""


class CompareTwoInput(BaseModel):
    a: str
    b: str
    dimensions: list[str]


class IdentifyMarketGapsInput(BaseModel):
    profiles: list[dict[str, Any]]


class IdentifyMarketGapsOutput(BaseModel):
    gaps: list[str]
    reasoning: str
    confidence_score: float = Field(ge=0, le=1)


class ValidateClaimInput(BaseModel):
    claim: str
    evidence: list[str]


class ValidateClaimOutput(BaseModel):
    verdict: bool
    reasoning: str
    confidence_score: float = Field(ge=0, le=1)


class FlagRisksInput(BaseModel):
    context: str


class RequestClarificationInput(BaseModel):
    question: str


class RequestClarificationOutput(BaseModel):
    answer: str


class PrioritizeGapsInput(BaseModel):
    gaps: list[dict[str, Any]]


class PrioritizeGapsOutput(BaseModel):
    ordered_ids: list[str]
    reasoning: str
    confidence_score: float = Field(ge=0, le=1)


class SummarizeFindingsInput(BaseModel):
    knowledge: list[dict[str, Any]]
    max_points: int = 12


class SummarizeFindingsOutput(BaseModel):
    bullets: list[str]
    reasoning: str
    confidence_score: float = Field(ge=0, le=1)


class CrossReferenceInput(BaseModel):
    claim: str
    knowledge: list[dict[str, Any]]


class CrossReferenceOutput(BaseModel):
    consistent: bool
    notes: str
    reasoning: str
    confidence_score: float = Field(ge=0, le=1)


class StateSnapshotInput(BaseModel):
    goal: str
    product: dict[str, Any] | None
    knowledge: list[dict[str, Any]]
    competitors: list[dict[str, Any]]
    gaps: list[dict[str, Any]]


TOOL_HELP: dict[str, str] = {
    "search_web": "Run a Google SERP search (SearchApi.io) and return titles, urls, snippets.",
    "extract_competitor_profile": "Structured competitor profile via LLM (public knowledge).",
    "compare_two_entities": "Produce a pairwise differentiation-style matrix slice.",
    "identify_market_gaps": "Surface market gaps comparing competitor narratives.",
    "validate_claim": "Check a claim versus provided textual evidence snippets.",
    "flag_risks": "Generate a categorized risk matrix for the supplied context.",
    "request_clarification": "(Stubbed) Non-blocking clarification placeholder.",
    "prioritize_gaps": "Reorder working gaps so the hardest questions come first.",
    "summarize_findings": "Compress accumulated knowledge bullets for prompt hygiene.",
    "cross_reference": "Self-check consistency of a claim against in-state knowledge.",
    "generate_swot": "Generate SWOT synthesis from snapshot state.",
    "generate_diff_matrix": "Generate full differentiation matrix from snapshot state.",
    "generate_risk_matrix": "Consolidated risk matrix synthesis from snapshot state.",
    "generate_investor_memo": "Write the VC-style memo from consolidated context.",
}


SEARCHAPI_ENDPOINT = "https://www.searchapi.io/api/v1/search"


def search_web(inp: SearchWebInput) -> SearchWebOutput:
    """Run a Google SERP query via SearchApi.io and normalize to SearchWebOutput."""
    key = (os.getenv("SEARCHAPI_API_KEY") or "").strip()
    if not key:
        return SearchWebOutput(
            results=[
                SearchResultItem(
                    title="Local stub (set SEARCHAPI_API_KEY)",
                    url="https://www.searchapi.io",
                    snippet=(
                        f"Search for: {inp.query} (top_k={inp.top_k}). "
                        "Configure SearchApi.io (https://www.searchapi.io) "
                        "and set SEARCHAPI_API_KEY in .env for live web results."
                    ),
                )
            ]
        )

    import httpx

    params = {"engine": "google", "q": inp.query, "num": inp.top_k}
    headers = {"Authorization": f"Bearer {key}"}
    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(SEARCHAPI_ENDPOINT, params=params, headers=headers)
        status = resp.status_code
        try:
            data = resp.json()
        except ValueError:
            data = {}
        if status >= 400:
            err_text = (data.get("error") if isinstance(data, dict) else None) or resp.text[:400]
            logger.warning(
                "SearchApi.io HTTP %s for query=%r error=%s",
                status,
                inp.query[:200],
                err_text,
            )
            return SearchWebOutput(
                results=[
                    SearchResultItem(
                        title=f"SearchApi.io error (HTTP {status})",
                        url="https://www.searchapi.io",
                        snippet=str(err_text)[:600],
                    )
                ]
            )
    except Exception as exc:
        logger.exception("SearchApi.io request crashed: %s", exc)
        return SearchWebOutput(
            results=[
                SearchResultItem(
                    title="SearchApi.io request failed",
                    url="https://www.searchapi.io",
                    snippet=f"{type(exc).__name__}: {exc}",
                )
            ]
        )

    if isinstance(data, dict) and data.get("error"):
        logger.warning(
            "SearchApi.io returned error field. query=%r error=%s",
            inp.query[:200],
            data.get("error"),
        )

    organic = (data.get("organic_results") if isinstance(data, dict) else None) or []
    out: list[SearchResultItem] = []
    for r in organic[: inp.top_k]:
        snippet = r.get("snippet") or ""
        if not snippet and isinstance(r.get("snippet_highlighted_words"), list):
            words = r.get("snippet_highlighted_words") or []
            snippet = " ".join(words) if words else ""
        out.append(
            SearchResultItem(
                title=r.get("title") or "",
                url=r.get("link") or "",
                snippet=snippet,
            )
        )

    if not out:
        err = data.get("error") if isinstance(data, dict) else None
        hint = (
            f"SearchApi.io returned no organic_results (query truncated: {inp.query[:320]!r}). "
            + (str(err) if err else "Check API quota, query wording, or try again.")
        )
        out.append(
            SearchResultItem(
                title="No web snippets returned",
                url="https://www.searchapi.io",
                snippet=hint,
            )
        )
    return SearchWebOutput(results=out)


def extract_competitor_profile(inp: ExtractCompetitorInput) -> CompetitorProfile:
    from llm_providers import get_tool_llm

    rp = get_tool_llm()
    system = (
        "You are an investment research analyst. Produce a structured competitor profile "
        "using credible public knowledge. Cite likely source types in `sources` URLs or names."
    )
    user = f"Competitor: {inp.name}\nContext hint: {inp.hint}\nReturn JSON only per schema."
    out, _, _ = rp.structured_call(CompetitorProfile, system, user, "extract_competitor", 0, pref="openai")
    return out


def compare_two_entities(inp: CompareTwoInput) -> DifferentiationMatrix:
    from llm_providers import get_tool_llm

    dims = inp.dimensions or [
        "solution",
        "go_to_market",
        "pricing",
        "differentiation",
        "target_segment",
        "moat",
    ]
    rp = get_tool_llm()
    system = "You compare two competitors on the given dimensions. Include both entities in `rows`."
    user = f"A={inp.a}\nB={inp.b}\nDimensions: {dims}"
    out, _, _ = rp.structured_call(
        DifferentiationMatrix,
        system,
        user,
        "compare_two",
        0,
        pref="gemini",
    )
    use_dims = out.dimensions or dims
    rows = dict(out.rows or {})
    for k in (inp.a, inp.b):
        if k not in rows:
            rows[k] = {d: "n/a" for d in use_dims}
    our_row = out.our_row if out.our_row else {d: "n/a" for d in use_dims}
    return DifferentiationMatrix(
        dimensions=use_dims,
        rows=rows,
        our_row=our_row,
        reasoning=out.reasoning,
        confidence_score=out.confidence_score,
    )


def identify_market_gaps(inp: IdentifyMarketGapsInput) -> IdentifyMarketGapsOutput:
    from llm_providers import get_tool_llm

    rp = get_tool_llm()
    system = "Identify plausible market / product gaps given competitor profiles."
    user = str(inp.profiles)[:12000]
    out, _, _ = rp.structured_call(IdentifyMarketGapsOutput, system, user, "identify_gaps", 0, pref="gemini")
    return out


def validate_claim(inp: ValidateClaimInput) -> ValidateClaimOutput:
    from llm_providers import get_tool_llm

    rp = get_tool_llm()
    system = "You verify whether a claim is supported by the supplied evidence snippets."
    user = f"Claim: {inp.claim}\nEvidence:\n" + "\n".join(f"- {e}" for e in inp.evidence)
    out, _, _ = rp.structured_call(ValidateClaimOutput, system, user, "validate_claim", 0, pref="openai")
    return out


def flag_risks(inp: FlagRisksInput) -> RiskMatrix:
    from llm_providers import get_tool_llm

    rp = get_tool_llm()
    system = "Produce a VC-style risk matrix grounded in the narrative context."
    user = inp.context[:16000]
    out, _, _ = rp.structured_call(RiskMatrix, system, user, "flag_risks", 0, pref="openai")
    return out


def request_clarification(inp: RequestClarificationInput) -> RequestClarificationOutput:
    return RequestClarificationOutput(
        answer=(
            f"(Auto) No live user is available. Default assumption: '{inp.question}' "
            "is acceptable to defer; continue with best-effort analysis."
        )
    )


def prioritize_gaps(inp: PrioritizeGapsInput) -> PrioritizeGapsOutput:
    from llm_providers import get_tool_llm

    rp = get_tool_llm()
    system = "Order gap IDs from most to least important for an investment memo."
    user = str(inp.gaps)[:8000]
    out, _, _ = rp.structured_call(PrioritizeGapsOutput, system, user, "prioritize_gaps", 0, pref="gemini")
    return out


def summarize_findings(inp: SummarizeFindingsInput) -> SummarizeFindingsOutput:
    from llm_providers import get_tool_llm

    rp = get_tool_llm()
    system = "Compress knowledge items into concise memo-ready bullets."
    user = str(inp.knowledge)[:12000] + f"\nMax bullets: {inp.max_points}"
    out, _, _ = rp.structured_call(SummarizeFindingsOutput, system, user, "summarize", 0, pref="gemini")
    return out


def cross_reference(inp: CrossReferenceInput) -> CrossReferenceOutput:
    from llm_providers import get_tool_llm

    rp = get_tool_llm()
    system = "Check whether the claim is consistent with the in-state knowledge base."
    user = f"Claim: {inp.claim}\nKnowledge:\n{str(inp.knowledge)[:12000]}"
    out, _, _ = rp.structured_call(CrossReferenceOutput, system, user, "cross_reference", 0, pref="openai")
    return out


def generate_swot(inp: StateSnapshotInput) -> SWOTAnalysis:
    from llm_providers import get_tool_llm

    rp = get_tool_llm()
    system = "Build a balanced SWOT using the provided product + market context."
    user = inp.model_dump_json()[:20000]
    out, _, _ = rp.structured_call(SWOTAnalysis, system, user, "generate_swot", 0, pref="gemini")
    return out


def generate_diff_matrix(inp: StateSnapshotInput) -> DifferentiationMatrix:
    from llm_providers import get_tool_llm

    rp = get_tool_llm()
    system = "Create a differentiation matrix including an 'Us' row vs named competitors."
    user = inp.model_dump_json()[:20000]
    out, _, _ = rp.structured_call(
        DifferentiationMatrix,
        system,
        user,
        "generate_diff_matrix",
        0,
        pref="gemini",
    )
    return out


def generate_risk_matrix(inp: StateSnapshotInput) -> RiskMatrix:
    from llm_providers import get_tool_llm

    rp = get_tool_llm()
    system = "Synthesize risks into a cohesive matrix with mitigations."
    user = inp.model_dump_json()[:20000]
    out, _, _ = rp.structured_call(RiskMatrix, system, user, "generate_risk_matrix", 0, pref="openai")
    return out


def generate_investor_memo(inp: StateSnapshotInput) -> InvestorMemo:
    from llm_providers import get_tool_llm

    rp = get_tool_llm()
    system = "Write a VC-style investor memo grounded strictly in supplied context."
    user = inp.model_dump_json()[:24000]
    out, _, _ = rp.structured_call(InvestorMemo, system, user, "generate_investor_memo", 0, pref="openai")
    return out


TOOL_REGISTRY: dict[str, tuple[type[BaseModel], Callable[..., BaseModel]]] = {
    "search_web": (SearchWebInput, search_web),
    "extract_competitor_profile": (ExtractCompetitorInput, extract_competitor_profile),
    "compare_two_entities": (CompareTwoInput, compare_two_entities),
    "identify_market_gaps": (IdentifyMarketGapsInput, identify_market_gaps),
    "validate_claim": (ValidateClaimInput, validate_claim),
    "flag_risks": (FlagRisksInput, flag_risks),
    "request_clarification": (RequestClarificationInput, request_clarification),
    "prioritize_gaps": (PrioritizeGapsInput, prioritize_gaps),
    "summarize_findings": (SummarizeFindingsInput, summarize_findings),
    "cross_reference": (CrossReferenceInput, cross_reference),
    "generate_swot": (StateSnapshotInput, generate_swot),
    "generate_diff_matrix": (StateSnapshotInput, generate_diff_matrix),
    "generate_risk_matrix": (StateSnapshotInput, generate_risk_matrix),
    "generate_investor_memo": (StateSnapshotInput, generate_investor_memo),
}


