# Agentic VC Analyst — How the agent thinks

A high-level view of how the autonomous VC analyst takes a founder's pitch and turns it into an investor memo — without any human prompting in the middle.

```mermaid
flowchart TD
    classDef input fill:#0f172a,stroke:#38bdf8,color:#e0f2fe,stroke-width:2px
    classDef phase fill:#1e293b,stroke:#94a3b8,color:#f1f5f9,stroke-width:2px
    classDef think fill:#4c1d95,stroke:#a78bfa,color:#ede9fe,stroke-width:2px
    classDef act   fill:#064e3b,stroke:#34d399,color:#d1fae5,stroke-width:2px
    classDef gate  fill:#78350f,stroke:#fbbf24,color:#fef3c7,stroke-width:2px
    classDef hl    fill:#7f1d1d,stroke:#fb7185,color:#ffe4e6,stroke-width:3px
    classDef out   fill:#1e3a8a,stroke:#60a5fa,color:#dbeafe,stroke-width:3px

    A([Founder pitches a startup idea<br/>in plain English]):::input
    A --> B[STEP 1 — Briefing<br/>LLM turns the pitch into a structured thesis<br/>+ seeds 5 priority diligence questions]:::phase

    B --> C{{RESEARCH LOOP — up to 15 turns}}:::phase

    subgraph R [What happens inside a single turn]
      direction TB
      D[THINK<br/>5-step tagged reasoning<br/>LOOKUP → LOGIC → PLAN → VERIFY → SYNTH]:::think
      D --> P[PICK A BRAIN<br/>Gemini for cheap recall<br/>OpenAI for sharper depth<br/>Agent chooses turn-by-turn]:::hl
      P --> E[PICK ONE TOOL<br/>search_web · extract_competitor<br/>validate_claim · flag_risks<br/>cross_reference · prioritize_gaps]:::think
      E --> F[ACT<br/>MCP server runs the chosen tool]:::act
      F --> G[INGEST<br/>Add facts · update competitors<br/>resolve gaps · raise confidence]:::act
    end

    C --> D
    G --> H{Confident enough?<br/>confidence ≥ 0.85<br/>AND zero open gaps}:::gate
    H -- No, keep digging --> D
    H -- Yes, ready to write --> J{{SYNTHESIS LOOP — up to 14 turns}}:::phase

    J --> K[Agent calls the memo builders<br/>SWOT · Differentiation Matrix<br/>Risk Matrix · Investor Memo]:::act
    K --> L{All 4 artifacts ready?}:::gate
    L -- No --> K
    L -- Yes --> M[AUTO-BACKFILL<br/>Any missing artifact is generated automatically]:::act

    M --> N([FINAL REPORT<br/>Investor memo + SWOT + Risks +<br/>Differentiation + full activity ledger]):::out

    %% Safety net
    D -. SELF-CHECK fails .-> X[FALLBACKS<br/>Unknown competitor → search_web first<br/>Tool errored → pick a different tool<br/>Unparseable JSON → safe default<br/>Ambiguous input → request_clarification]:::hl
    X -. retry .-> D
```

## What makes this agent actually agentic

- **It chooses its own next move.** Every turn the planner emits one structured `AgentDecision` — picking the tool, the arguments, and even which LLM should run the next step.
- **It knows when to stop.** Two stop gates: research ends when confidence ≥ 0.85 with no open gaps; synthesis ends when the four investor artifacts exist.
- **Reasoning is tagged and auditable.** Each decision contains a 5-step trace labeled `LOOKUP / LOGIC / PLAN / VERIFY / SYNTH` — including a mandatory self-check before acting.
- **Multi-provider, per-turn.** Gemini handles cheap recall; OpenAI handles sharper synthesis. The agent picks per turn and falls back across providers on failure.
- **Tools live behind MCP.** Reasoning and action are cleanly separated — the agent decides, the MCP server executes.
- **Fallbacks are first-class.** Bad JSON, missing args, errored tool, unknown competitor — each has a documented recovery path so the loop never stalls.
- **Everything is logged in plain language.** A live activity ledger streams to the Streamlit UI so you can watch the agent think.

## Suggested social caption

> Built an autonomous VC analyst that takes a one-paragraph pitch and produces a full investor memo — SWOT, differentiation matrix, risk matrix, the works.
>
> No scripted pipeline. The agent picks its own tools, picks its own model (Gemini vs OpenAI) turn-by-turn, self-checks before every action, and decides on its own when it's confident enough to stop.
>
> Reasoning → Action → Ingest → Re-decide. Until it's done.
