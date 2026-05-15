"""Autonomous VC analyst agent: MCP-backed research + synthesis."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import threading
import uuid
from collections.abc import Callable
from datetime import datetime
from typing import Any, Literal

from mcp import ClientSession
from pydantic import ValidationError

from llm_providers import build_resilient_provider
from logging_setup import configure_logging, get_logger, log_event
from mcp_client import call_tool_json, stdio_stack
from pydantic_models import (
    AgentActivityRecord,
    AgentDecision,
    AgentState,
    CompetitorProfile,
    DifferentiationMatrix,
    FinalReport,
    GapItem,
    InvestorMemo,
    KnowledgeItem,
    ProductInput,
    ProviderChoice,
    RiskMatrix,
    SWOTAnalysis,
    ToolCall,
)
from tools_impl import (
    PrioritizeGapsInput,
    StateSnapshotInput,
    SummarizeFindingsInput,
    TOOL_HELP,
    TOOL_REGISTRY,
)

MAX_MAIN_TURNS = 15
MAX_SYNTH_TURNS = 14

logger = get_logger(__name__)

_GEN = frozenset(
    {"generate_swot", "generate_diff_matrix", "generate_risk_matrix", "generate_investor_memo"}
)

RESEARCH_TOOLS = sorted([name for name in TOOL_REGISTRY if name not in _GEN])


def _nid() -> str:
    return uuid.uuid4().hex[:12]


def _emit_activity(
    state: AgentState, *, kind: str, title: str, summary: str, detail: dict[str, Any] | None = None
) -> None:
    detail_dict = dict(detail or {})
    state.activity_log.append(
        AgentActivityRecord(
            id=_nid(),
            timestamp=datetime.utcnow(),
            turn=state.turn,
            kind=kind,  # type: ignore[arg-type]
            title=title,
            summary=summary,
            detail=detail_dict,
        )
    )
    log_event(
        logger,
        kind=kind,
        turn=state.turn,
        title=title,
        summary=summary,
        detail=detail_dict,
    )


def _catalog(tool_names: list[str]) -> str:
    rows: list[str] = []
    for n in sorted(set(tool_names) | {"stop"}):
        if n == "stop":
            rows.append(
                '- stop — finish this phase early when every necessary evidence pass is '
                "complete (research), or memo artifacts exist (synthesis)."
            )
            continue
        if n not in TOOL_REGISTRY:
            continue
        keys = list(TOOL_REGISTRY[n][0].model_json_schema().get("properties", {}).keys())
        rows.append(f"- {n}: {TOOL_HELP.get(n, n)}\n  JSON fields: {keys}")
    return "\n".join(rows)


_SYSTEM_CORE = """ROLE
You are an autonomous venture analyst. Each turn you choose exactly ONE MCP tool to advance the diligence dossier, and emit ONE `AgentDecision` JSON object — nothing else.

────────────────────────────────────────────────────────
1. REASONING PROTOCOL — think before you answer
────────────────────────────────────────────────────────
Inside the `reasoning` field, lay out a numbered, step-by-step trace (5 short steps). Tag each step with the dominant reasoning type so downstream graders can audit it:
  [LOOKUP]   — recalling a fact already in knowledge/gaps
  [LOGIC]    — deductive / causal inference
  [ARITH]    — numeric or sizing math
  [PLAN]     — choosing what to do next
  [SYNTH]    — combining evidence into a claim
  [VERIFY]   — sanity-checking a prior step

Required step skeleton (keep each step ≤ 2 sentences):
  1. [LOOKUP]  What does the current snapshot tell me? (facts, open gaps, recent tool calls)
  2. [LOGIC]   Which gap is the highest-leverage to attack next, and why?
  3. [PLAN]    Which single tool from the eligible catalogue best closes that gap?
  4. [VERIFY]  SELF_CHECK — does this tool fit the CURRENT_PHASE gate? Are tool_args populated from real state (not invented)? Is updated_confidence consistent with evidence volume?
  5. [SYNTH]   One-line commitment: "I will call <tool> to obtain <expected artefact>."

────────────────────────────────────────────────────────
2. OUTPUT CONTRACT — structured, parseable, single object
────────────────────────────────────────────────────────
Return exactly ONE JSON object matching the `AgentDecision` schema. No markdown fences, no prose before or after.

Schema (all fields required):
{
  "reasoning":          str,   # the 5 tagged steps above, joined by newlines
  "chosen_tool":        str,   # MUST be a literal name from the Eligible toolkit catalogue, or "stop"
  "tool_args":          dict,  # JSON object whose keys match that tool's schema; {} is allowed for synthesis exports
  "expected_gain":      str,   # one sentence: what new evidence or artefact this call should yield
  "updated_confidence": float, # in [0,1]; raise only when prior evidence supports it
  "provider_choice": {
    "provider": "gemini" | "openai",   # which backbone runs the NEXT beat
    "model":    str,                   # concrete model id from that provider
    "why":      str                    # one short justification (cost vs. depth trade-off)
  }
}

Hard constraints:
  • `chosen_tool` ∈ Eligible toolkit catalogue ∪ {"stop"}. Anything else is a protocol violation.
  • Never invent financial figures, funding amounts, traction numbers, or competitor facts that are not already present in `knowledge` snippets. If you need such a figure, your decision MUST be a research tool call (e.g. `search_web`) — not a fabricated claim.
  • Gemini = economical default; OpenAI = sharper but costlier. Pick provider deliberately.

────────────────────────────────────────────────────────
3. REASONING vs. TOOL USE — keep them separate
────────────────────────────────────────────────────────
  • `reasoning` is where you THINK (no side effects, no fabricated tool output).
  • `chosen_tool` + `tool_args` is where you ACT (the MCP host runs it; the result returns next turn).
  • Do NOT simulate, predict, or hallucinate the tool's response inside `reasoning`. Only state what you expect to learn.

────────────────────────────────────────────────────────
4. CONVERSATION-LOOP AWARENESS
────────────────────────────────────────────────────────
This is a multi-turn loop. Every turn you receive a fresh planner snapshot containing: confidence meter, fact count, competitor count, top unresolved gaps, latest dossier excerpts, and the last 5 tool calls. Treat that snapshot as ground truth — your prior turns are already reflected in it. Do not repeat a tool call that just ran successfully unless new gaps require it.

────────────────────────────────────────────────────────
5. SELF-CHECK & FALLBACKS — what to do when uncertain
────────────────────────────────────────────────────────
Before committing, run the VERIFY step. If ANY check fails, choose the documented fallback instead:

  • Unknown competitor name needed → fallback: `search_web` first (do NOT call `extract_competitor_profile` with an invented name).
  • Required field genuinely ambiguous → fallback: `request_clarification` with a precise question.
  • Never put angle‑bracket placeholders (e.g. `<product name>`, `<industry>`) inside `tool_args`; copy real strings from the snapshot (`product.name`, dossier excerpts, goal).
  • A recent tool call errored → fallback: pick a DIFFERENT tool that addresses the same gap; do not retry blindly.
  • Confidence ≥ 0.85 AND no open gaps remain (research phase) → fallback: `stop`.
  • Synthesis phase AND all four artefacts (swot, diff_matrix, risk_matrix, memo) exist → fallback: `stop`.
  • If you are unsure which gap to attack, prefer the highest-priority open gap (P5 > P1). When still tied, prefer evidence-gathering (`search_web`, `extract_competitor_profile`) over synthesis.

If you are not confident, LOWER `updated_confidence` — never inflate it to mask uncertainty.

────────────────────────────────────────────────────────
6. WORKED EXAMPLE (format only — do not copy values)
────────────────────────────────────────────────────────
{
  "reasoning": "1. [LOOKUP] Snapshot shows 4 facts, 0 competitor profiles, top gap P5 'Who pays first?'.\\n2. [LOGIC] Without competitors I cannot frame wedge defensibility.\\n3. [PLAN] Run search_web for landscape SERP to seed competitor names.\\n4. [VERIFY] SELF_CHECK: research phase ✓, args use product name from state ✓, confidence rise modest (0.12→0.18) ✓.\\n5. [SYNTH] I will call search_web to obtain candidate competitor names and pricing hints.",
  "chosen_tool": "search_web",
  "tool_args": {"query": "<product name> competitor landscape pricing 2025", "top_k": 6},
  "expected_gain": "3–6 SERP snippets naming live competitors and pricing signals.",
  "updated_confidence": 0.18,
  "provider_choice": {"provider": "gemini", "model": "gemini-3.1-flash-lite", "why": "Cheap recall pass; depth not yet required."}
}

Emit only the JSON object. No commentary, no code fences."""


def _pref_llm(state: AgentState) -> Literal["gemini", "openai"]:
    starter = os.getenv("AGENT_DEFAULT_PROVIDER", "gemini").strip().lower()
    base: Literal["gemini", "openai"] = "openai" if starter == "openai" else "gemini"
    if not state.decisions:
        return base
    nxt = state.decisions[-1].provider_choice.provider
    return "openai" if nxt == "openai" else "gemini"


def snapshot(state: AgentState) -> dict[str, Any]:
    return StateSnapshotInput(
        goal=state.goal[:9000],
        product=state.product_input.model_dump(mode="json") if state.product_input else None,
        knowledge=[k.model_dump(mode="json") for k in state.knowledge[-120:]],
        competitors=[c.model_dump(mode="json") for c in state.competitors],
        gaps=[g.model_dump(mode="json") for g in state.gaps],
    ).model_dump(mode="json")


def snapshot_text(state: AgentState, limit: int = 24) -> str:
    return "\n".join(k.fact for k in state.knowledge[-limit:])


def _render(state: AgentState) -> str:
    open_gaps = [g for g in state.gaps if g.status == "open"]
    open_sorted = sorted(open_gaps, key=lambda gg: (-gg.priority, len(gg.question)))[:11]
    parts = [
        f"Planner turn: {state.turn}",
        f"Confidence meter: {state.confidence:.2f}",
        f"Facts: {len(state.knowledge)} • Competitors: {len(state.competitors)}",
        f"Issues awaiting answers: {len(open_gaps)}",
        "",
        "Top unresolved questions:",
        *[f"  • P{gg.priority}: {gg.question}" for gg in open_sorted],
        "",
        "Latest dossier excerpts:",
        *[f"  ({k.confidence:.0f}%) {k.fact[:220]}" for k in state.knowledge[-10:]],
        "",
        "Recent toolkit calls:",
        *[
            f"  • {tc.tool_name} — {tc.latency_ms}ms" + (" ⚠️" if tc.error else "")
            for tc in state.tool_calls[-5:]
        ],
    ]
    return "\n".join(parts)


def _seed_gaps(state: AgentState) -> None:
    seeds = (
        ("Who pays first and what's the undeniable wedge?", 5),
        ("Which competitors could commoditize us fastest?", 5),
        ("What regulator or counterpart risk is underestimated?", 4),
        ("What proofs for revenue or pilots are weakest?", 4),
        ("What is the pragmatic TAM story?", 3),
    )
    for q, prio in seeds:
        state.gaps.append(GapItem(id=_nid(), question=q, priority=prio))


def reconcile_gaps(state: AgentState) -> None:
    for g in state.gaps:
        if g.status != "open":
            continue
        q = g.question.lower()
        if ("compete" in q or "landscape" in q) and len(state.competitors) >= 2:
            g.status = "resolved"
        # Search snippets name competitors; extracted profiles are optional for exit criteria.
        elif "commodit" in q and len(state.knowledge) >= 6:
            g.status = "resolved"
        if ("buy" in q or "wedge" in q) and len(state.knowledge) >= 10:
            g.status = "resolved"


def _default_web_search_query(state: AgentState) -> str:
    if state.product_input and state.product_input.name.strip():
        return (
            state.product_input.name.strip() + " competitor landscape VC startups funding 2025"
        )[:460]
    return (state.goal[:180] + " competitive landscape startups").strip()[:460]


def _search_query_is_placeholder(q: str | None) -> bool:
    if not (q or "").strip():
        return True
    text = q.strip()
    if "<" in text and ">" in text:
        return True
    lowered = text.lower()
    return any(
        tok in lowered for tok in ("<product name>", "<industry>", "<product>", "<company>")
    )


def coerce_args(tool: str, state: AgentState, args: dict[str, Any] | None) -> dict[str, Any]:
    if tool in _GEN:
        return snapshot(state)
    merged: dict[str, Any] = dict(args or {})

    if tool == "search_web":
        raw_q = merged.get("query")
        merged.setdefault(
            "query",
            raw_q
            or _default_web_search_query(state),
        )
        if _search_query_is_placeholder(str(merged.get("query", ""))):
            merged["query"] = _default_web_search_query(state)
        merged.setdefault("top_k", 6)
        return TOOL_REGISTRY[tool][0].model_validate(merged).model_dump()

    if tool == "summarize_findings":
        merged.setdefault("knowledge", [k.model_dump() for k in state.knowledge[-45:]])
        merged.setdefault("max_points", merged.get("max_points") or 12)
        return SummarizeFindingsInput.model_validate(merged).model_dump()

    if tool == "prioritize_gaps":
        merged.setdefault("gaps", [g.model_dump() for g in state.gaps if g.status == "open"])
        return PrioritizeGapsInput.model_validate(merged).model_dump()

    if tool == "identify_market_gaps":
        merged.setdefault("profiles", [c.model_dump() for c in state.competitors[-6:]])
        return TOOL_REGISTRY[tool][0].model_validate(merged).model_dump()

    if tool == "extract_competitor_profile":
        if not merged.get("name"):
            merged["name"] = (
                state.competitors[0].name
                if state.competitors
                else (
                    os.getenv("HARDCODE_COMPANY")
                    if os.getenv("HARDCODE_COMPANY")
                    else "Unknown competitor — please search_web first."
                )
            )
        merged.setdefault("hint", snapshot_text(state, 14)[:2000])
        return TOOL_REGISTRY[tool][0].model_validate(merged).model_dump()

    if tool == "compare_two_entities":
        names = [c.name for c in state.competitors[:4]]
        merged.setdefault("a", merged.get("a") or (names[0] if names else ""))
        merged.setdefault("b", merged.get("b") or (names[1] if len(names) > 1 else names[0] if names else ""))
        merged.setdefault("dimensions", merged.get("dimensions") or [])
        return TOOL_REGISTRY[tool][0].model_validate(merged).model_dump()

    if tool == "validate_claim":
        merged.setdefault("claim", merged.get("claim") or state.goal[:320])
        merged.setdefault("evidence", merged.get("evidence") or [k.fact for k in state.knowledge[-15:]])
        return TOOL_REGISTRY[tool][0].model_validate(merged).model_dump()

    if tool == "cross_reference":
        merged.setdefault("claim", merged.get("claim") or state.goal[:400])
        merged.setdefault("knowledge", merged.get("knowledge") or [k.model_dump() for k in state.knowledge[-20:]])
        return TOOL_REGISTRY[tool][0].model_validate(merged).model_dump()

    if tool == "flag_risks":
        merged.setdefault(
            "context",
            merged.get("context")
            or f"{state.goal[:2400]}\n\nFacts:\n{snapshot_text(state)}",
        )
        return TOOL_REGISTRY[tool][0].model_validate(merged).model_dump()

    if tool == "request_clarification":
        merged.setdefault("question", merged.get("question") or "Proceed with inferred assumptions?")

    return TOOL_REGISTRY[tool][0].model_validate(merged).model_dump()


def _strip_meta(blob: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in blob.items() if not str(k).startswith("_meta")}


def assimilate_payload(state: AgentState, name: str, payload: dict[str, Any], tc_id: str) -> None:
    err_mark = payload.get("_meta_is_error")

    def remember_fact(text: str, label: str, conf: float) -> None:
        state.knowledge.append(
            KnowledgeItem(
                id=_nid(),
                fact=text[:2000],
                source=label[:400],
                confidence=conf,
                supporting_tool_call_id=tc_id,
            )
        )
        _emit_activity(
            state,
            kind="knowledge",
            title="Added factual note",
            summary=text[:450] + ("…" if len(text) > 450 else ""),
            detail={"evidence_quality": round(conf, 3), "source_label": label},
        )

    if err_mark:
        msg = payload.get("error") or payload.get("raw_text") or "Unknown failure."
        _emit_activity(
            state,
            kind="tool_error",
            title=f"Toolkit error while running `{name}`",
            summary=str(msg)[:620],
            detail={"tool_name": name},
        )
        return

    blob = _strip_meta(payload)

    if name == "search_web":
        for row in blob.get("results") or []:
            title_s = str(row.get("title", "")).strip()
            url = str(row.get("url", "")).strip()
            snip = str(row.get("snippet", "")).strip()
            remember_fact(f"{title_s}: {snip}", f"SERP excerpt ({url})", 0.51)
        state.confidence = min(1.0, state.confidence + 0.03)

    elif name == "extract_competitor_profile":
        dossier = CompetitorProfile.model_validate(blob)
        state.competitors = [c for c in state.competitors if c.name.lower() != dossier.name.lower()]
        state.competitors.append(dossier)
        remember_fact(f"{dossier.name}: {dossier.positioning}", "Competitive dossier", dossier.confidence_score)
        state.confidence = min(1.0, max(state.confidence, dossier.confidence_score * 0.8))

    elif name == "compare_two_entities":
        state.diff_matrix = DifferentiationMatrix.model_validate(blob)

    elif name == "identify_market_gaps":
        for line in blob.get("gaps") or []:
            snippet = str(line).strip()
            if snippet:
                state.gaps.append(GapItem(id=_nid(), question=snippet[:600], priority=3))

    elif name == "flag_risks":
        state.risk_matrix = RiskMatrix.model_validate(blob)

    elif name == "validate_claim":
        verdict = bool(blob.get("verdict"))
        conf = float(blob.get("confidence_score", 0.55))
        remember_fact(f"Validated claim ⇒ {verdict}: {blob.get('reasoning','')[:220]}", "Claim validation", conf)
        if verdict:
            state.confidence = min(1.0, state.confidence + 0.04)

    elif name == "request_clarification":
        remember_fact(str(blob.get("answer", "")), "Automated clarification", 0.35)

    elif name == "prioritize_gaps":
        rank = {gid: idx for idx, gid in enumerate(blob.get("ordered_ids") or [])}
        state.gaps.sort(key=lambda gg: rank.get(gg.id, len(rank)))

    elif name == "summarize_findings":
        for bullet in blob.get("bullets") or []:
            remember_fact(str(bullet), "Condensed dossier rollup", float(blob.get("confidence_score", 0.61)))

    elif name == "cross_reference":
        remember_fact(str(blob.get("notes", "")), "Consistency pass", float(blob.get("confidence_score", 0.53)))
        if bool(blob.get("consistent")):
            state.confidence = min(1.0, state.confidence + 0.03)

    elif name == "generate_swot":
        state.swot = SWOTAnalysis.model_validate(blob)
        _emit_activity(
            state,
            kind="synthesis",
            title="Compiled SWOT",
            summary="You can inspect strengths, weaknesses, opportunities, threats in outputs.",
            detail={},
        )

    elif name == "generate_diff_matrix":
        state.diff_matrix = DifferentiationMatrix.model_validate(blob)

    elif name == "generate_risk_matrix":
        state.risk_matrix = RiskMatrix.model_validate(blob)

    elif name == "generate_investor_memo":
        state.memo = InvestorMemo.model_validate(blob)
        _emit_activity(
            state,
            kind="synthesis",
            title="Investment memorandum drafted",
            summary=f"{state.memo.headline}",
            detail={"verdict_code": state.memo.verdict},
        )

    reconcile_gaps(state)
    state.confidence = min(1.0, float(state.confidence))


def _memos_ready(state: AgentState) -> bool:
    return (
        state.memo is not None
        and state.swot is not None
        and state.diff_matrix is not None
        and state.risk_matrix is not None
    )


def finalize_report(state: AgentState) -> FinalReport:
    product = (
        state.product_input
        or ProductInput(
            name="Unresolved product thesis",
            one_liner=state.goal[:240],
            target_market="Not specified",
            description=state.goal[:2800],
            reasoning="Automatically inferred fallback",
            confidence_score=state.confidence,
        )
    )

    dm = state.diff_matrix or DifferentiationMatrix(
        dimensions=["wedge", "go_to_market", "moat"],
        rows={},
        our_row={
            ax: "(auto) Derived from founding narrative "
            + state.goal[:60]
            for ax in ["wedge", "go_to_market", "moat"]
        },
        reasoning="Incomplete differentiation — synthesized placeholder.",
        confidence_score=min(state.confidence, 0.42),
    )
    rm = state.risk_matrix or RiskMatrix(
        risks=[], reasoning="Risk pass incomplete.", confidence_score=0.35
    )
    sw = state.swot or SWOTAnalysis(
        strengths=[], weaknesses=[], opportunities=[], threats=[], reasoning="Incomplete SWOT.", confidence_score=0.35
    )
    memo = state.memo or InvestorMemo(
        headline=f"Board note — {product.name}",
        problem=product.description[:320],
        solution=product.one_liner,
        market_size="Defer detailed sizing.",
        competition="Consult differentiation matrix artifact.",
        differentiation=product.description[:420],
        risks="See synthesized risk ledger.",
        ask="Operational diligence checkpoints remain.",
        verdict="watchlist",
        reasoning="Fallback memo text because synthesis stalled.",
        confidence_score=state.confidence,
    )
    snap = state.model_copy(deep=True)
    snap.done = True
    return FinalReport(
        product=product,
        competitors=list(state.competitors),
        diff_matrix=dm,
        risk_matrix=rm,
        swot=sw,
        memo=memo,
        full_state=snap,
    )


async def execute_tool(session: ClientSession | None, state: AgentState, tool: str, args: dict[str, Any]) -> None:
    if session is None:
        raise RuntimeError("MCP session missing.")
    fused = coerce_args(tool, state, args)
    call_id = _nid()
    teaser = json.dumps(fused, ensure_ascii=False)
    _emit_activity(
        state,
        kind="tool_started",
        title=f"Running `{tool}`",
        summary=teaser[:900] + ("…" if len(teaser) > 900 else ""),
        detail={"arg_keys": list(fused.keys())[:18]},
    )
    payload = await call_tool_json(session, tool, fused)
    latency_ms = int(payload.get("_meta_latency_ms", 0))

    snapshot_args = fused
    err_val = payload.get("error") if payload.get("_meta_is_error") else None
    state.tool_calls.append(
        ToolCall(
            id=call_id,
            tool_name=tool,
            args=snapshot_args,
            result=_strip_meta(payload) if not err_val else None,
            error=str(err_val) if err_val else None,
            timestamp=datetime.utcnow(),
            latency_ms=latency_ms,
        )
    )
    status = bool(not payload.get("_meta_is_error"))
    _emit_activity(
        state,
        kind="tool_finished" if status else "tool_error",
        title=(
            "`{0}` succeeded in {1} ms".format(tool, latency_ms)
            if status
            else f"`{tool}` failed after {latency_ms} ms"
        ),
        summary="Payload accepted by planner." if status else str(err_val or "Unknown error"),
        detail={"latency_ms": latency_ms},
    )
    assimilate_payload(state, tool, payload, call_id)


def research_terminal(stop_flag: bool, state: AgentState) -> bool:
    if stop_flag:
        return True
    open_left = any(g.status == "open" for g in state.gaps)
    return bool(state.confidence >= 0.85 and not open_left)


async def synth_backfill(session: ClientSession, state: AgentState) -> None:
    backlog = (
        ("generate_swot", state.swot),
        ("generate_diff_matrix", state.diff_matrix),
        ("generate_risk_matrix", state.risk_matrix),
        ("generate_investor_memo", state.memo),
    )
    for tool_name, artefact in backlog:
        if artefact is None:
            await execute_tool(session, state, tool_name, {})


def normalize_choice(
    state: AgentState,
    decision: AgentDecision,
    *,
    phase: Literal["research", "synthesis"],
    allowed: list[str],
) -> AgentDecision:
    allow = set(allowed + ["stop"])
    if decision.chosen_tool in allow:
        return decision
    alt = (
        "summarize_findings" if phase == "research" else "generate_investor_memo"
    )
    patched_args: dict[str, Any] = {}
    if alt == "summarize_findings":
        patched_args = SummarizeFindingsInput(
            knowledge=[kk.model_dump() for kk in state.knowledge[-32:]],
            max_points=10,
        ).model_dump()

    pc = decision.provider_choice
    adjusted = AgentDecision(
        reasoning=decision.reasoning[:420]
        + f" [adjusted invalid `{decision.chosen_tool}` → `{alt}`]",
        chosen_tool=alt,
        tool_args=patched_args,
        expected_gain="Automatic recovery selection.",
        updated_confidence=min(1.0, state.confidence),
        provider_choice=pc,
    )

    _emit_activity(
        state,
        kind="error",
        title="Corrected malformed tool slug",
        summary=f"Saw `{decision.chosen_tool}` which is incompatible with {phase} phase gates.",
        detail={"fallback": alt},
    )
    return adjusted


async def plan_step(
    rp,
    state: AgentState,
    *,
    permitted: list[str],
    phase: Literal["research", "synthesis"],
) -> AgentDecision:
    appendix = ""
    if phase == "research":
        appendix = "\nCURRENT_PHASE=research — never call synthesis exports yet."
    else:
        appendix = "\nCURRENT_PHASE=synthesis — only call memo builders or literal stop."

    system = (
        _SYSTEM_CORE
        + appendix
        + "\n\nEligible toolkit catalogue:\n"
        + _catalog(permitted + ["stop"])
    )
    user = _render(state)

    pref = _pref_llm(state)
    _emit_activity(
        state,
        kind="llm_started",
        title='"Thinking step" queued',
        summary=f"Tapping {pref} backbone for `{phase}` maneuver selection.",
        detail={"preference": pref},
    )

    try:
        answer, anchor_trace, traced = rp.structured_call(
            AgentDecision,
            system,
            user + "\nReturn AgentDecision JSON only.",
            purpose=f"{phase}_decision",
            turn=state.turn,
            pref=pref,
        )
    except ValidationError as ve:
        _emit_activity(
            state,
            kind="error",
            title="Planner produced an unparseable AgentDecision; using safe fallback",
            summary=str(ve)[:600],
            detail={"phase": phase, "preference": pref},
        )
        fallback_tool = (
            "summarize_findings" if phase == "research" else "generate_investor_memo"
        )
        answer = AgentDecision(
            reasoning=f"[fallback] Validator rejected planner output ({len(ve.errors())} errors); "
            f"defaulting to {fallback_tool} to keep the loop alive.",
            chosen_tool=fallback_tool,
            tool_args={},
            expected_gain="Safe recovery selection.",
            updated_confidence=state.confidence,
            provider_choice=ProviderChoice(
                provider=pref,
                model=os.getenv("OPENAI_MODEL" if pref == "openai" else "GEMINI_MODEL", "auto"),
                why="Fallback after malformed planner JSON.",
            ),
        )
        anchor_trace = None  # type: ignore[assignment]
        traced = []

    state.traces.extend(traced)

    _emit_activity(
        state,
        kind="llm_finished",
        title="Planner produced AgentDecision payload",
        summary=f"Chosen path → `{answer.chosen_tool}` (expectation: {answer.expected_gain[:240]}…)",
        detail={
            "latency_ms": getattr(anchor_trace, "latency_ms", 0) if anchor_trace else 0,
            "provider": getattr(anchor_trace, "provider", pref) if anchor_trace else pref,
            "model": getattr(anchor_trace, "model", "fallback") if anchor_trace else "fallback",
            "prompt_tokens": getattr(anchor_trace, "prompt_tokens", None) if anchor_trace else None,
            "completion_tokens": getattr(anchor_trace, "completion_tokens", None) if anchor_trace else None,
            "thinking_excerpt": answer.reasoning[:1200],
        },
    )

    normalized = normalize_choice(state, answer, phase=phase, allowed=permitted)
    bumped = normalized.model_copy(
        update={
            "updated_confidence": min(1.0, max(state.confidence, normalized.updated_confidence))
        }
    )
    state.decisions.append(bumped)
    state.confidence = max(state.confidence, bumped.updated_confidence)
    logger.info(
        "decision phase=%s turn=%s tool=%s provider=%s/%s confidence=%.3f",
        phase,
        state.turn,
        bumped.chosen_tool,
        bumped.provider_choice.provider,
        bumped.provider_choice.model,
        bumped.updated_confidence,
    )
    return bumped


def _push(state: AgentState, sink: Callable[[dict[str, Any]], None], tag: str, **extras: Any) -> None:
    envelope: dict[str, Any] = {
        "type": tag,
        "state_dump": json.loads(state.model_dump_json()),
        **extras,
    }
    sink(envelope)
    logger.debug(
        "push envelope=%s turn=%s confidence=%.3f facts=%d competitors=%d gaps_open=%d",
        tag,
        state.turn,
        state.confidence,
        len(state.knowledge),
        len(state.competitors),
        sum(1 for g in state.gaps if g.status == "open"),
    )


async def agent_run_async(goal: str, sink: Callable[[dict[str, Any]], None]) -> FinalReport | None:
    rp = build_resilient_provider()
    report: FinalReport | None = None
    logger.info("agent_run_async starting — goal_chars=%d", len(goal or ""))

    async with stdio_stack() as (pipe_in, pipe_out):
        async with ClientSession(pipe_in, pipe_out) as session:
            await session.initialize()
            state = AgentState(goal=goal.strip()[:12000])

            _emit_activity(
                state,
                kind="phase",
                title="Briefing underway",
                summary="Breaking your pitch down into investor-grade structure.",
                detail={},
            )
            _push(state, sink, "tick")

            pref0: Literal["openai", "gemini"] = "openai" if os.getenv("OPENAI_API_KEY") else "gemini"
            thesis, thesis_trace, bundle = rp.structured_call(
                ProductInput,
                _SYSTEM_CORE,
                goal[:8400],
                "extract_company_brief",
                state.turn,
                pref=pref0,
            )
            state.product_input = thesis
            state.traces.extend(bundle)
            state.confidence = max(state.confidence, thesis.confidence_score * 0.45)
            _seed_gaps(state)

            _emit_activity(
                state,
                kind="llm_finished",
                title="Structured your pitch hypothesis",
                summary=f"Synthetic codename `{thesis.name}` ready for scrutiny.",
                detail={
                    "provider": thesis_trace.provider,
                    "model": thesis_trace.model,
                    "latency_ms": thesis_trace.latency_ms,
                    "confidence_score": thesis.confidence_score,
                },
            )

            cycles = 0
            while cycles < MAX_MAIN_TURNS:
                choice = await plan_step(rp, state, permitted=list(RESEARCH_TOOLS), phase="research")
                manual_stop = choice.chosen_tool == "stop"
                _push(state, sink, "tick")

                if manual_stop or research_terminal(manual_stop, state):
                    break

                await execute_tool(session, state, choice.chosen_tool, choice.tool_args)
                state.turn += 1
                cycles += 1
                _push(state, sink, "tick")

            _emit_activity(
                state,
                kind="phase",
                title="Entering synthesis",
                summary="Converting dossier fragments into VC-facing sections.",
                detail={},
            )
            synth_loops = 0
            while synth_loops < MAX_SYNTH_TURNS and not _memos_ready(state):
                permitted_synth = sorted(_GEN)
                move = await plan_step(rp, state, permitted=permitted_synth, phase="synthesis")
                if move.chosen_tool == "stop" and _memos_ready(state):
                    break
                if move.chosen_tool != "stop":
                    await execute_tool(session, state, move.chosen_tool, move.tool_args)
                    state.turn += 1

                synth_loops += 1
                _push(state, sink, "tick")

            await synth_backfill(session, state)
            report = finalize_report(state)
            log_blob = json.dumps(
                [r.model_dump(mode="json") for r in state.activity_log],
                indent=2,
                ensure_ascii=False,
            )

            _emit_activity(
                state,
                kind="complete",
                title="Run complete — memo package ready",
                summary="Exports below include investor memo plus provenance trail.",
                detail={"facts_total": len(state.knowledge)},
            )

            _push(
                state,
                sink,
                "done",
                artifact_serialized=report.model_dump(mode="json"),
                structured_activity=log_blob,
                investor_memo=report.memo.model_dump(mode="json"),
            )

    return report


def _exception_messages(exc: BaseException) -> list[str]:
    """Flatten ExceptionGroup / TaskGroup wrappers so Streamlit shows the real failure."""
    if isinstance(exc, BaseExceptionGroup):
        out: list[str] = []
        for sub in exc.exceptions:
            out.extend(_exception_messages(sub))
        return out or [f"{type(exc).__name__}: {exc}"]
    return [f"{type(exc).__name__}: {exc}"]


def worker(goal: str, sink: Callable[[dict[str, Any]], None]) -> None:
    configure_logging(role="agent")
    try:
        asyncio.run(agent_run_async(goal, sink))
    except BaseException as exc:
        parts = _exception_messages(exc)
        message = " | ".join(parts) if parts else repr(exc)
        logger.exception("Agent worker crashed: %s", message)
        sink(
            {
                "type": "error",
                "message": message,
            }
        )


def run_agent_background(goal: str, outbound: queue.Queue) -> threading.Thread:

    target = outbound.put

    def _wrap() -> None:
        worker(goal, target)

    t = threading.Thread(target=_wrap, daemon=True)
    t.start()
    return t


__all__ = [
    "run_agent_background",
    "worker",
    "agent_run_async",
    "finalize_report",
]
