"""Domain models, agent memory, tracing, and UI activity records."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

# ── Domain ──────────────────────────────────────────────────────────────────


class ProductInput(BaseModel):
    name: str
    one_liner: str
    target_market: str
    description: str
    reasoning: str
    confidence_score: float = Field(ge=0, le=1)


class CompetitorProfile(BaseModel):
    name: str
    positioning: str
    pricing: str | None
    strengths: list[str]
    weaknesses: list[str]
    sources: list[str]
    reasoning: str
    confidence_score: float = Field(ge=0, le=1)


class DifferentiationMatrix(BaseModel):
    dimensions: list[str]
    rows: dict[str, dict[str, str]]
    our_row: dict[str, str]
    reasoning: str
    confidence_score: float


class RiskItem(BaseModel):
    category: Literal["market", "timing", "execution", "regulatory", "tech"]
    description: str
    severity: int = Field(ge=1, le=5)
    likelihood: int = Field(ge=1, le=5)
    mitigation: str


class RiskMatrix(BaseModel):
    risks: list[RiskItem]
    reasoning: str
    confidence_score: float


class SWOTAnalysis(BaseModel):
    strengths: list[str]
    weaknesses: list[str]
    opportunities: list[str]
    threats: list[str]
    reasoning: str
    confidence_score: float


class InvestorMemo(BaseModel):
    headline: str
    problem: str
    solution: str
    market_size: str
    competition: str
    differentiation: str
    risks: str
    ask: str
    verdict: Literal["strong_invest", "invest", "pass", "watchlist"]
    reasoning: str
    confidence_score: float


# ── Tracing ───────────────────────────────────────────────────────────────────


class AgentTrace(BaseModel):
    turn: int
    provider: Literal["gemini", "openai"]
    model: str
    purpose: str
    latency_ms: int
    prompt_tokens: int | None
    completion_tokens: int | None
    timestamp: datetime


class AgentActivityRecord(BaseModel):
    """User-facing audit log row (friendly copy + structured detail)."""

    id: str
    timestamp: datetime
    turn: int = Field(ge=0)
    kind: Literal[
        "phase",
        "llm_started",
        "llm_finished",
        "decision",
        "tool_started",
        "tool_finished",
        "tool_error",
        "knowledge",
        "gap",
        "confidence",
        "fallback",
        "synthesis",
        "complete",
        "error",
    ]
    title: str
    summary: str
    detail: dict[str, Any] = Field(default_factory=dict)


# ── Agent memory ────────────────────────────────────────────────────────────


class KnowledgeItem(BaseModel):
    id: str
    fact: str
    source: str
    confidence: float = Field(ge=0, le=1)
    supporting_tool_call_id: str | None


class GapItem(BaseModel):
    id: str
    question: str
    priority: int = Field(ge=1, le=5)
    status: Literal["open", "resolved", "deferred"] = "open"


class ToolCall(BaseModel):
    id: str
    tool_name: str
    args: dict[str, Any]
    result: dict[str, Any] | None = None
    error: str | None = None
    timestamp: datetime
    latency_ms: int


class ProviderChoice(BaseModel):
    provider: Literal["gemini", "openai"]
    model: str
    why: str


class AgentDecision(BaseModel):
    reasoning: str
    chosen_tool: str
    tool_args: dict[str, Any]
    expected_gain: str
    updated_confidence: float = Field(ge=0, le=1)
    provider_choice: ProviderChoice


class AgentState(BaseModel):
    goal: str
    product_input: ProductInput | None = None
    competitors: list[CompetitorProfile] = Field(default_factory=list)
    diff_matrix: DifferentiationMatrix | None = None
    risk_matrix: RiskMatrix | None = None
    swot: SWOTAnalysis | None = None
    memo: InvestorMemo | None = None
    knowledge: list[KnowledgeItem] = Field(default_factory=list)
    gaps: list[GapItem] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    decisions: list[AgentDecision] = Field(default_factory=list)
    traces: list[AgentTrace] = Field(default_factory=list)
    activity_log: list[AgentActivityRecord] = Field(default_factory=list)
    confidence: float = 0.0
    turn: int = 0
    done: bool = False
    synthesis_needed: bool = False

    model_config = {"extra": "ignore"}


class FinalReport(BaseModel):
    product: ProductInput
    competitors: list[CompetitorProfile]
    diff_matrix: DifferentiationMatrix
    risk_matrix: RiskMatrix
    swot: SWOTAnalysis
    memo: InvestorMemo
    full_state: AgentState
