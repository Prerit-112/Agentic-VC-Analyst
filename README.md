# Agentic VC Analyst

Autonomous MCP-backed diligence agent (`PLAN.md`) with Gemini + OpenAI, SearchApi.io web search, Streamlit dashboard, and a plain-language agent activity ledger.

## Quick start

```bash
cd Assignment 5
python -m venv .venv
.venv/Scripts/activate        # PowerShell / cmd
pip install -r requirements.txt
copy .env.example .env       # Windows
```

Populate `.env` with `OPENAI_API_KEY`, `GOOGLE_API_KEY`, and optionally `SEARCHAPI_API_KEY` from [SearchApi.io](https://www.searchapi.io) — 100 free requests on signup (omit for stubbed search hints).

Launch UI:

```bash
streamlit run app.py
```

## Suggested manual testing steps

1. **Environment**: Confirm `.env` loads (keys present; typo-free). Without keys expect immediate LLM/tool chain failures surfaced in Agent activity expander.
2. **Cold MCP**: Launch app; first run spins `mcp_server.py` subprocess; watch activity log for `tool_finished`/`tool_error` streaks validating stdio MCP wiring.
3. **Smoke pitch**: Paste a concise B2B idea (problem, wedge, ICP); click **Run diligence** — progress bar advances; collapsible transcript shows milestones, reasoning spans, MCP calls with nested JSON audit fields.
4. **SearchApi.io**: Repeat with realistic query + valid `SEARCHAPI_API_KEY`; confirm web snippets ingest into knowledge entries (versus stub notice when unset).
5. **Multi-provider failover**: Optionally unset one backbone key temporarily; resilient wrapper should failover (look for `:fallback` trace purposes in technical metadata when enabled).
6. **Outputs**: Verify post-run tabs (**Investor memo**, SWOT, Risks, Competitors, Downloads) populate; JSON exports open cleanly in editors.
7. **Regression**: Trigger **Clear session**; rerun with different geography vertical to confirm session reset (queue + activity slate).

## Operational notes

- UI auto-refreshes every ~0.45s while agents run (`st.rerun`).
- MCP tools live under `tools_impl.py` / server `mcp_server.py`; activity rows append to `AgentState.activity_log` for audit narratives.
- Set `AGENT_DEFAULT_PROVIDER=openai|gemini` to bias planner defaults (per-turn overrides still emanate from `AgentDecision.provider_choice`).

## Logs

Everything the agent does is persisted under `logs/` (git-ignored) by `logging_setup.py`:

- `logs/app.log` — rolling history (5 MB × 5 backups) for the Streamlit process and the agent worker thread.
- `logs/mcp.log` — rolling history for the MCP tool subprocess.
- `logs/run-<UTC>-<role>-<pid>.log` — one fresh file per process launch, ideal for inspecting a single session end-to-end.

Each `AgentActivityRecord` (phase changes, planner reasoning, LLM call traces, MCP tool starts/finishes, errors) is mirrored from the in-memory `AgentState.activity_log` into these files. Tune verbosity with `LOG_LEVEL` (file, default `DEBUG`) and `LOG_CONSOLE_LEVEL` (stderr, default `INFO`).



## Prompt test results from perplexity based on prompt_guidance.md

{
  "explicit_reasoning": true,
  "structured_output": true,
  "tool_separation": true,
  "conversation_loop": true,
  "instructional_framing": true,
  "internal_self_checks": true,
  "reasoning_type_awareness": true,
  "fallbacks": true,
  "overall_clarity": "Outstanding prompt design: highly robust, clear, and comprehensive for structured reasoning and tool use."
}