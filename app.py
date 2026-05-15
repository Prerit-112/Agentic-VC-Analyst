"""Streamlit dashboard - Agentic VC Analyst (Google-style UI shell)."""

from __future__ import annotations

import json
import queue
import textwrap
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

from logging_setup import configure_logging, current_run_log  # noqa: E402 — after env

configure_logging(role="app")

import streamlit as st  # noqa: E402 — after env for downstream imports

from agent import run_agent_background  # noqa: E402


def gm_css() -> str:
    return """
<style>
:root {
  --gm-primary: #1a73e8;
  --gm-on-primary: #ffffff;
  --gm-surface: #fafafa;
  --gm-surface-elev: #ffffff;
  --gm-outline: #dadce0;
  --gm-on-surface: #202124;
  --gm-muted: #5f6368;
}
html, body {
  font-family: "Roboto", "Google Sans", "Segoe UI", system-ui, -apple-system, sans-serif !important;
}
.gm-slab {padding:14px;border-radius:10px;background:var(--gm-surface-elev);
border:1px solid var(--gm-outline);box-shadow:0 1px 2px rgb(60 64 67 / .12);}
</style>
<link href="https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;600&family=Roboto+Flex:wght@400;600&display=swap" rel="stylesheet">
"""


KIND_VOICE: dict[str, tuple[str, str]] = {
    "phase": ("Milestone", "The agent shifted to a new workflow stage."),
    "llm_started": ("Reasoning", "Planner is querying a frontier model."),
    "llm_finished": ("Thinking finished", "The model proposed the next action."),
    "decision": ("Plan locked in", "A toolkit step was prioritized."),
    "tool_started": ("Tool begins", "MCP subprocess is executing a capability."),
    "tool_finished": ("Tool succeeds", "JSON payload returned cleanly."),
    "tool_error": ("Tool issue", "A tool invocation failed (details below)."),
    "knowledge": ("Evidence added", "A fact entered living memory."),
    "gap": ("Open gap", "A question remains unanswered."),
    "confidence": ("Confidence tweak", "The agent refreshed its certainty heuristic."),
    "fallback": ("Failover", "Switched backbone after instability."),
    "synthesis": ("Assembly", "A memo-ready block was synthesized."),
    "complete": ("Complete", "The memo package finished."),
    "error": ("Run error", "Unexpected failure."),
}


def humanize(kind: str) -> tuple[str, str]:
    return KIND_VOICE.get(kind, ("Update", "Progress inside the autonomy loop."))


def drain(mail: queue.Queue) -> list[dict[str, Any]]:
    pkt: list[dict[str, Any]] = []
    while True:
        try:
            pkt.append(mail.get_nowait())
        except queue.Empty:
            break
    return pkt


def render_blurb(rec: dict[str, Any]) -> tuple[str, str]:
    """Return (compact title, Markdown body)."""
    k = str(rec.get("kind", "phase"))
    head, sub = humanize(k)
    ts = rec.get("timestamp", "")
    title = rec.get("title", "").strip()
    summary = textwrap.shorten(str(rec.get("summary", "")), width=420, placeholder=" …")
    line1 = f"{head} • {title or k}"
    body = (
        f"*{sub}*\n\n_timestamp: `{ts}` · turn `{rec.get('turn', '-')}`_\n\n"
        f"{summary}"
    )
    return line1, body


st.set_page_config(
    page_title="Agentic VC Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)


if "mailbox" not in st.session_state:
    st.session_state.mailbox = queue.Queue()
if "busy" not in st.session_state:
    st.session_state.busy = False
if "last_packet" not in st.session_state:
    st.session_state.last_packet = None
if "activity_rows" not in st.session_state:
    st.session_state.activity_rows = []


packets = drain(st.session_state.mailbox)
for pkt in packets:
    st.session_state.last_packet = pkt
    t = pkt.get("type")
    if t == "tick":
        sd = pkt.get("state_dump") or {}
        logs = sd.get("activity_log")
        if logs:
            st.session_state.activity_rows = list(logs)
    elif t == "done":
        st.session_state.busy = False
        sd = pkt.get("state_dump") or {}
        if sd.get("activity_log"):
            st.session_state.activity_rows = list(sd["activity_log"])
    elif t == "error":
        st.session_state.busy = False
        st.session_state.activity_rows.append(
            {
                "id": "fatal",
                "timestamp": "",
                "turn": -1,
                "kind": "error",
                "title": "Fatal run error",
                "summary": str(pkt.get("message", "")),
                "detail": {},
            }
        )


st.markdown(gm_css(), unsafe_allow_html=True)
st.title("Agentic VC Analyst")
st.caption(
    "Material‑inspired diligence workspace with live MCP + multi‑model reasoning transcripts."
)


c1, c2 = st.columns((2.0, 1.0))

with c1:
    goal = st.text_area(
        "Startup narrative",
        height=190,
        placeholder="Pitch the idea — problem, wedge, monetization hypotheses, traction…",
    )

with c2:
    st.markdown('<div class="gm-slab">', unsafe_allow_html=True)
    go = st.button("Run diligence", type="primary", use_container_width=True)
    reset = st.button("Clear session", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    lf = (
        float((st.session_state.last_packet or {}).get("state_dump", {}).get("confidence", 0.0))
        if isinstance(st.session_state.last_packet, dict)
        else 0.0
    )
    st.progress(min(1.0, max(0.0, lf)))
    st.caption(f"Dossier readiness heuristic (~{lf*100:.0f}% — qualitative only)")


if reset:
    st.session_state.busy = False
    st.session_state.mailbox = queue.Queue()
    st.session_state.last_packet = None
    st.session_state.activity_rows = []


if go and goal.strip():
    st.session_state.busy = True
    st.session_state.mailbox = queue.Queue()
    st.session_state.activity_rows = []
    run_agent_background(goal.strip(), st.session_state.mailbox)


journal = st.expander("Agent activity • plain‑language transcript", expanded=False)
with journal:
    st.caption(
        "Collapsed by default — open to inspect what the autonomy loop chose, queried, learned, "
        "and synthesized. Each row nests JSON detail for auditors."
    )
    rows = list(reversed(st.session_state.activity_rows))
    if not rows:
        st.info("Kick off **Run diligence** above; streamed events fill this ledger automatically.")
    else:
        for rec in rows:
            if isinstance(rec, dict):
                hdr, body_md = render_blurb(rec)
            else:
                hdr, body_md = str(rec), ""
            ee = st.expander(hdr, expanded=False)
            with ee:
                st.markdown(body_md)
                det = rec.get("detail") if isinstance(rec, dict) else {}
                if det:
                    st.markdown("###### Technical metadata")
                    st.json(det)


_lp = st.session_state.last_packet
if isinstance(_lp, dict) and _lp.get("type") == "done":
    st.success("Artifacts ready.")
    memo = dict(_lp.get("investor_memo") or {})
    art = dict(_lp.get("artifact_serialized") or {})
    t_memo, t_swot, t_risk, t_comp, t_dl = st.tabs(
        ["Investor memo", "SWOT", "Risks", "Competitors", "Downloads"]
    )
    lines = [f"# {memo.get('headline', '')}\n"]
    for fld in ["problem", "solution", "market_size", "competition", "differentiation", "risks", "ask"]:
        lines.append(f"## {fld.replace('_', ' ').title()}\n{memo.get(fld,'')}\n")
    verdict = memo.get("verdict", "").replace("_", " ")
    lines.append(f"\n### Verdict\n{verdict}\n")
    t_memo.markdown("\n".join(lines))

    sw = art.get("swot") or {}
    bullet = "**Strengths** — "
    bullet += "; ".join(sw.get("strengths", []))
    bullet += "\n\n**Weaknesses** — " + "; ".join(sw.get("weaknesses", []))
    bullet += "\n\n**Opportunities** — " + "; ".join(sw.get("opportunities", []))
    bullet += "\n\n**Threats** — " + "; ".join(sw.get("threats", []))
    t_swot.markdown(bullet)

    rk = []
    for r in (art.get("risk_matrix") or {}).get("risks", []) or []:
        rk.append(f"- _(s{r.get('severity')}/ℓ{r.get('likelihood')})_ {r.get('category','')} — {r.get('description','')}")
    t_risk.markdown("\n".join(rk) if rk else "_No risks enumerated._")

    comp_md = []
    for c in art.get("competitors", []) or []:
        nm = str(c.get("name", ""))
        pos = str(c.get("positioning", ""))
        comp_md.append(f"### {nm}\n{pos}\n")
    t_comp.markdown("\n".join(comp_md) if comp_md else "_No competitor dossiers captured._")

    log_txt = _lp.get(
        "structured_activity",
        json.dumps(st.session_state.activity_rows, ensure_ascii=False, indent=2, default=str),
    )
    report_txt = json.dumps(art, ensure_ascii=False, indent=2, default=str)

    col_d1, col_d2 = t_dl.columns(2)
    col_d1.download_button(
        "agent_activity_log.json",
        log_txt,
        file_name="agent_activity_log.json",
        mime="application/json",
        use_container_width=True,
    )
    col_d2.download_button(
        "final_report.json",
        report_txt,
        file_name="final_report.json",
        mime="application/json",
        use_container_width=True,
    )


_log_path = current_run_log()
if _log_path is not None:
    st.caption(
        f"Session log on disk: `{_log_path}` — rolling history in "
        "`logs/app.log` (UI + agent thread) and `logs/mcp.log` (tool subprocess)."
    )


if st.session_state.busy:
    time.sleep(0.45)
    st.rerun()

