"""stdio MCP server exposing VC analyst tools via FastMCP decorators."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from dotenv import load_dotenv
from pydantic import Field

load_dotenv(Path(__file__).resolve().parent / ".env")

from logging_setup import configure_logging, get_logger  # noqa: E402 — after env load

configure_logging(role="mcp")
logger = get_logger(__name__)

from mcp.server.fastmcp import FastMCP  # noqa: E402 — after env load

from pydantic_models import (  # noqa: E402
    CompetitorProfile,
    DifferentiationMatrix,
    InvestorMemo,
    RiskMatrix,
    SWOTAnalysis,
)
from tools_impl import (  # noqa: E402
    TOOL_HELP,
    CompareTwoInput,
    CrossReferenceInput,
    CrossReferenceOutput,
    ExtractCompetitorInput,
    FlagRisksInput,
    IdentifyMarketGapsInput,
    IdentifyMarketGapsOutput,
    PrioritizeGapsInput,
    PrioritizeGapsOutput,
    RequestClarificationInput,
    RequestClarificationOutput,
    SearchWebInput,
    SearchWebOutput,
    StateSnapshotInput,
    SummarizeFindingsInput,
    SummarizeFindingsOutput,
    ValidateClaimInput,
    ValidateClaimOutput,
    compare_two_entities as compare_two_entities_impl,
    cross_reference as cross_reference_impl,
    extract_competitor_profile as extract_competitor_profile_impl,
    flag_risks as flag_risks_impl,
    generate_diff_matrix as generate_diff_matrix_impl,
    generate_investor_memo as generate_investor_memo_impl,
    generate_risk_matrix as generate_risk_matrix_impl,
    generate_swot as generate_swot_impl,
    identify_market_gaps as identify_market_gaps_impl,
    prioritize_gaps as prioritize_gaps_impl,
    request_clarification as request_clarification_impl,
    search_web as search_web_impl,
    summarize_findings as summarize_findings_impl,
    validate_claim as validate_claim_impl,
)

mcp = FastMCP("agentic-vc-analyst-tools")


def _tool_title(name: str) -> str:
    return name.replace("_", " ").title()


@mcp.tool(name="search_web", title=_tool_title("search_web"), description=TOOL_HELP["search_web"])
def search_web(
    query: str,
    top_k: Annotated[int, Field(default=5, ge=1, le=10)] = 5,
) -> SearchWebOutput:
    return search_web_impl(SearchWebInput(query=query, top_k=top_k))


@mcp.tool(
    name="extract_competitor_profile",
    title=_tool_title("extract_competitor_profile"),
    description=TOOL_HELP["extract_competitor_profile"],
)
def extract_competitor_profile(name: str, hint: str = "") -> CompetitorProfile:
    return extract_competitor_profile_impl(ExtractCompetitorInput(name=name, hint=hint))


@mcp.tool(
    name="compare_two_entities",
    title=_tool_title("compare_two_entities"),
    description=TOOL_HELP["compare_two_entities"],
)
def compare_two_entities(a: str, b: str, dimensions: list[str]) -> DifferentiationMatrix:
    return compare_two_entities_impl(CompareTwoInput(a=a, b=b, dimensions=dimensions))


@mcp.tool(
    name="identify_market_gaps",
    title=_tool_title("identify_market_gaps"),
    description=TOOL_HELP["identify_market_gaps"],
)
def identify_market_gaps(profiles: list[dict[str, Any]]) -> IdentifyMarketGapsOutput:
    return identify_market_gaps_impl(IdentifyMarketGapsInput(profiles=profiles))


@mcp.tool(
    name="validate_claim",
    title=_tool_title("validate_claim"),
    description=TOOL_HELP["validate_claim"],
)
def validate_claim(claim: str, evidence: list[str]) -> ValidateClaimOutput:
    return validate_claim_impl(ValidateClaimInput(claim=claim, evidence=evidence))


@mcp.tool(name="flag_risks", title=_tool_title("flag_risks"), description=TOOL_HELP["flag_risks"])
def flag_risks(context: str) -> RiskMatrix:
    return flag_risks_impl(FlagRisksInput(context=context))


@mcp.tool(
    name="request_clarification",
    title=_tool_title("request_clarification"),
    description=TOOL_HELP["request_clarification"],
)
def request_clarification(question: str) -> RequestClarificationOutput:
    return request_clarification_impl(RequestClarificationInput(question=question))


@mcp.tool(
    name="prioritize_gaps",
    title=_tool_title("prioritize_gaps"),
    description=TOOL_HELP["prioritize_gaps"],
)
def prioritize_gaps(gaps: list[dict[str, Any]]) -> PrioritizeGapsOutput:
    return prioritize_gaps_impl(PrioritizeGapsInput(gaps=gaps))


@mcp.tool(
    name="summarize_findings",
    title=_tool_title("summarize_findings"),
    description=TOOL_HELP["summarize_findings"],
)
def summarize_findings(
    knowledge: list[dict[str, Any]],
    max_points: int = 12,
) -> SummarizeFindingsOutput:
    return summarize_findings_impl(SummarizeFindingsInput(knowledge=knowledge, max_points=max_points))


@mcp.tool(
    name="cross_reference",
    title=_tool_title("cross_reference"),
    description=TOOL_HELP["cross_reference"],
)
def cross_reference(claim: str, knowledge: list[dict[str, Any]]) -> CrossReferenceOutput:
    return cross_reference_impl(CrossReferenceInput(claim=claim, knowledge=knowledge))


def _state_snapshot(
    goal: str,
    product: dict[str, Any] | None,
    knowledge: list[dict[str, Any]],
    competitors: list[dict[str, Any]],
    gaps: list[dict[str, Any]],
) -> StateSnapshotInput:
    return StateSnapshotInput(
        goal=goal,
        product=product,
        knowledge=knowledge,
        competitors=competitors,
        gaps=gaps,
    )


@mcp.tool(name="generate_swot", title=_tool_title("generate_swot"), description=TOOL_HELP["generate_swot"])
def generate_swot(
    goal: str,
    product: dict[str, Any] | None,
    knowledge: list[dict[str, Any]],
    competitors: list[dict[str, Any]],
    gaps: list[dict[str, Any]],
) -> SWOTAnalysis:
    return generate_swot_impl(
        _state_snapshot(goal, product, knowledge, competitors, gaps),
    )


@mcp.tool(
    name="generate_diff_matrix",
    title=_tool_title("generate_diff_matrix"),
    description=TOOL_HELP["generate_diff_matrix"],
)
def generate_diff_matrix(
    goal: str,
    product: dict[str, Any] | None,
    knowledge: list[dict[str, Any]],
    competitors: list[dict[str, Any]],
    gaps: list[dict[str, Any]],
) -> DifferentiationMatrix:
    return generate_diff_matrix_impl(
        _state_snapshot(goal, product, knowledge, competitors, gaps),
    )


@mcp.tool(
    name="generate_risk_matrix",
    title=_tool_title("generate_risk_matrix"),
    description=TOOL_HELP["generate_risk_matrix"],
)
def generate_risk_matrix(
    goal: str,
    product: dict[str, Any] | None,
    knowledge: list[dict[str, Any]],
    competitors: list[dict[str, Any]],
    gaps: list[dict[str, Any]],
) -> RiskMatrix:
    return generate_risk_matrix_impl(
        _state_snapshot(goal, product, knowledge, competitors, gaps),
    )


@mcp.tool(
    name="generate_investor_memo",
    title=_tool_title("generate_investor_memo"),
    description=TOOL_HELP["generate_investor_memo"],
)
def generate_investor_memo(
    goal: str,
    product: dict[str, Any] | None,
    knowledge: list[dict[str, Any]],
    competitors: list[dict[str, Any]],
    gaps: list[dict[str, Any]],
) -> InvestorMemo:
    return generate_investor_memo_impl(
        _state_snapshot(goal, product, knowledge, competitors, gaps),
    )


def main() -> int:
    logger.info("Starting FastMCP stdio server (agentic-vc-analyst-tools)")
    mcp.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
