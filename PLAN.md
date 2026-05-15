# Agentic VC Analyst — Design Plan

> An autonomous, multi-turn agent that takes a startup idea in plain English and produces a VC-style competitive analysis. The agent reasons over a typed living state, picks tools from an MCP server (stdio), self-selects between Gemini and OpenAI per turn, and decides on its own when it is confident enough to stop.

---

## 1. Goals & Non-Goals

**Goals**
- One input → one final `InvestorMemo`, with no human prompting mid-run.
- Every LLM call validated through Pydantic (structured output).
- Tool selection, tool order, and stopping condition are all decided **by the agent**, not hardcoded.
- Every LLM call traced (provider, model, latency, tokens, turn).
- Multi-provider: agent picks **Gemini** (cheap reasoning) or **OpenAI** (high-quality synthesis) per turn, with cross-provider fallback on error.
- Streamlit UI streams the agent's reasoning, knowledge, gaps, and tool calls live.

**Non-Goals**
- No vector store / RAG pipeline (knowledge is held in `AgentState` only).
- No multi-user persistence — single-session in-memory run.
- No fine-tuning. Off-the-shelf models only.

---

## 2. Confirmed Stack

| Concern | Choice | Why |
| --- | --- | --- |
| LLMs | Gemini + OpenAI (multi-provider) | Cost/quality split; native structured output on both |
| Web search | SerpAPI (`google-search-results`) | Reliable Google SERP, simple API |
| MCP transport | stdio (official `mcp` Python SDK) | Matches assignment spec; client launches server as subprocess |
| UI | Streamlit | Fastest path to a live trace UI in pure Python |
| Validation | Pydantic v2 | Schemas double as LLM tool/response definitions |
| Reliability | `tenacity` | Retry + cross-provider fallback |

---

## 3. File Layout

```text
Assignment 5/
├── pydantic_models.py     # Domain + agent-memory models
├── mcp_server.py          # stdio MCP server exposing every tool
├── tools_impl.py          # Real tool logic (importable by server + tests)
├── mcp_client.py          # Async stdio client; builds OpenAI + Gemini tool schemas
├── llm_providers.py       # Unified Gemini/OpenAI wrapper; emits AgentTrace
├── agent.py               # Autonomous loop: run_agent(goal) -> FinalReport
├── app.py                 # Streamlit UI
├── requirements.txt
├── .env.example           # OPENAI_API_KEY, GOOGLE_API_KEY, SERPAPI_API_KEY
└── README.md
```

---

## 4. Pydantic Models (`pydantic_models.py`)

Every model that an LLM call produces carries `reasoning: str` and `confidence_score: float` — this is the prompt-validation contract.

### 4.1 Domain models

```python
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
    dimensions: list[str]                    # 5–6 axes
    rows: dict[str, dict[str, str]]          # {competitor: {dimension: value}}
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
```

### 4.2 Tracing

```python
class AgentTrace(BaseModel):
    turn: int
    provider: Literal["gemini", "openai"]
    model: str
    purpose: str                             # "decide" | "extract" | "synthesize" | ...
    latency_ms: int
    prompt_tokens: int | None
    completion_tokens: int | None
    timestamp: datetime
```

### 4.3 Agent memory ("living state")

```python
class KnowledgeItem(BaseModel):
    id: str
    fact: str
    source: str                              # tool_name + url/citation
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
    args: dict
    result: dict | None
    error: str | None = None
    timestamp: datetime
    latency_ms: int

class ProviderChoice(BaseModel):
    provider: Literal["gemini", "openai"]
    model: str
    why: str

class AgentDecision(BaseModel):
    reasoning: str                           # the prompt-validation field
    chosen_tool: str                         # MCP tool name OR "stop"
    tool_args: dict
    expected_gain: str                       # what gap this should close
    updated_confidence: float = Field(ge=0, le=1)
    provider_choice: ProviderChoice          # agent self-selects next provider

class AgentState(BaseModel):
    goal: str
    product_input: ProductInput | None = None
    knowledge: list[KnowledgeItem] = []
    gaps: list[GapItem] = []
    tool_calls: list[ToolCall] = []
    decisions: list[AgentDecision] = []
    traces: list[AgentTrace] = []
    confidence: float = 0.0
    turn: int = 0
    done: bool = False

class FinalReport(BaseModel):
    product: ProductInput
    competitors: list[CompetitorProfile]
    diff_matrix: DifferentiationMatrix
    risk_matrix: RiskMatrix
    swot: SWOTAnalysis
    memo: InvestorMemo
    full_state: AgentState
```

---

## 5. MCP Tools (`mcp_server.py`)

All tools have **Pydantic input + Pydantic output** so `mcp_client.py` can auto-generate JSON-schema tool definitions for both OpenAI and Gemini.

### 5.1 Tools required by the spec

| Tool | Input | Output |
| --- | --- | --- |
| `search_web` | `{query: str, top_k: int = 5}` | `{results: list[{title, url, snippet}]}` (SerpAPI-backed) |
| `extract_competitor_profile` | `{name: str, hint: str = ""}` | `CompetitorProfile` |
| `compare_two_entities` | `{a: str, b: str, dimensions: list[str]}` | `DifferentiationMatrix` (subset) |
| `identify_market_gaps` | `{profiles: list[CompetitorProfile]}` | `{gaps: list[str], reasoning, confidence_score}` |
| `validate_claim` | `{claim: str, evidence: list[str]}` | `{verdict: bool, reasoning, confidence_score}` |
| `flag_risks` | `{context: str}` | `RiskMatrix` |
| `request_clarification` | `{question: str}` | `{answer: str}` *(stubbed — UI surfaces it; in v1 returns a templated default so the loop never blocks)* |

### 5.2 Additional tools I'm proposing

These exist because the agent otherwise has no way to **maintain state quality** or **synthesize** without hardcoded logic.

| Tool | Purpose |
| --- | --- |
| `prioritize_gaps(gaps)` | Reorder open `GapItem`s by importance — agent calls when its gap list grows messy |
| `summarize_findings(items)` | Compress accumulated `KnowledgeItem`s before they bloat the prompt window |
| `cross_reference(claim, knowledge)` | Check a claim against current `KnowledgeItem`s (in-state self-check, no web call) |
| `generate_swot(state)` | Build `SWOTAnalysis` from state |
| `generate_diff_matrix(state)` | Build `DifferentiationMatrix` from state |
| `generate_risk_matrix(state)` | Build `RiskMatrix` from state |
| `generate_investor_memo(state)` | Build final `InvestorMemo` |

> Synthesis is itself an agentic tool choice — the agent decides *when* and *in what order* to call the `generate_*` tools. There is no hardcoded "now run the synthesis pipeline" step.

---

## 6. Agent Loop (`agent.py`)

```mermaid
flowchart TD
    Start([goal: str]) --> Init[Build initial AgentState<br/>seed gaps from goal]
    Init --> Decide[LLM call with full state<br/>returns AgentDecision Pydantic]
    Decide --> Stop{chosen_tool == 'stop'<br/>OR confidence >= 0.85<br/>AND no open gaps?}
    Stop -- yes --> Synth[Agent calls generate_* tools<br/>builds FinalReport]
    Stop -- no --> Exec[Execute chosen tool via MCP client]
    Exec --> Update[Append KnowledgeItems<br/>resolve/add Gaps<br/>recompute confidence]
    Update --> Trace[Append AgentTrace + ToolCall]
    Trace --> Guard{turn lt MAX_TURNS=15?}
    Guard -- yes --> Decide
    Guard -- no --> Synth
    Synth --> Done([FinalReport])
```

### 6.1 Decision prompt (sketch)

The decision turn prompt always contains:
1. The original goal
2. A compressed view of `AgentState` (knowledge, gaps, recent tool calls, current confidence)
3. The list of available tools with their Pydantic input schemas
4. An instruction to return a single `AgentDecision` (structured output)

```python
decision = provider.structured_call(
    response_model=AgentDecision,
    system=AGENT_SYSTEM_PROMPT,
    user=render_state_view(state) + render_tool_catalog(tools),
    purpose="decide",
)
```

### 6.2 What makes it truly agentic (mapped to spec)

| Spec requirement | Where it lives |
| --- | --- |
| Living state that the agent reads + updates each turn | `AgentState` is passed *into* every decision prompt and mutated after every tool call |
| Picks from a toolkit, not a script | `AgentDecision.chosen_tool` is free-form (any registered MCP tool); no fixed order |
| Decides when to stop | Loop exits when `chosen_tool == "stop"` or `confidence >= 0.85` with zero open gaps |
| Can change direction | After each tool result, the next decision sees the updated state and may resolve old gaps + add new ones (e.g. switching competitor set after a search reveals wrong category) |
| Self-verification | System prompt instructs the agent to call `validate_claim` / `cross_reference` on its own conclusions before stopping |
| Multi-provider tracing | `AgentTrace` appended on every `provider.structured_call()`, including provider, model, latency, tokens, turn |

---

## 7. MCP Client (`mcp_client.py`)

- Launches `mcp_server.py` as a subprocess via `mcp.client.stdio.stdio_client`.
- On startup: `await session.list_tools()` → builds **two parallel tool registries**:
  - `openai_tools: list[dict]` — OpenAI function-calling JSON schema
  - `gemini_tools: list[genai.types.Tool]` — Gemini function declarations
  - Both derived from the tool's input Pydantic model via `model.model_json_schema()`.
- `await call_tool(name: str, args: BaseModel) -> BaseModel`:
  1. Serializes the input model to JSON
  2. Invokes the MCP tool
  3. Parses the response back into the declared output model
  4. Wraps the call in a `ToolCall` record and returns both

---

## 8. LLM Providers (`llm_providers.py`)

Single interface, two implementations:

```python
class LLMProvider(Protocol):
    name: Literal["gemini", "openai"]
    def structured_call(
        self,
        response_model: type[BaseModel],
        system: str,
        user: str,
        purpose: str,
        tools: list[dict] | None = None,
    ) -> tuple[BaseModel, AgentTrace]: ...
```

- **Gemini**: `google-genai` SDK with `response_schema=response_model` → native Pydantic parsing.
- **OpenAI**: `openai` SDK with `response_format=response_model` (or `.parse()` in the new beta) → native Pydantic parsing.
- Both implementations record latency + token counts into an `AgentTrace` returned alongside the result.
- A `ResilientProvider` wraps both with `tenacity`: retries the chosen provider, then falls back to the other on persistent failure (still tracing both attempts).

---

## 9. Streamlit UI (`app.py`)

- **Input pane**: text area for the startup idea + "Run analysis" button.
- Agent runs in a **background thread**; pushes typed events (`DecisionEvent`, `KnowledgeEvent`, `GapEvent`, `ToolCallEvent`, `TraceEvent`, `DoneEvent`) to a `queue.Queue`.
- **Live panes** (auto-refresh while running):
  - Reasoning trace — each `AgentDecision.reasoning` as it arrives
  - Knowledge table — growing list of `KnowledgeItem`
  - Open gaps — priority-badged list
  - Tool calls — collapsible JSON
  - Confidence gauge — `st.progress`
  - Provider/model badge per turn
- **On completion**: tabs for **Investor Memo / SWOT / Differentiation / Risks / Competitors / Full Trace (downloadable JSON)**.

---

## 10. Stopping Condition

The agent stops when **either**:
- It explicitly emits `AgentDecision(chosen_tool="stop", ...)`, **or**
- `state.confidence >= 0.85` AND no `GapItem.status == "open"`, **or**
- `state.turn >= MAX_TURNS` (safety cap = 15)

In all three cases the loop transitions into the **synthesis phase**, which is itself an agentic sequence: the agent decides which `generate_*` tool to call next until it has produced enough pieces to assemble a `FinalReport`.

---

## 11. Worked Example (illustrative path)

Input: *"A B2B SaaS that uses LLMs to automate insurance claim adjudication"*

A possible (non-deterministic) trajectory:
1. `search_web("LLM insurance claim adjudication startups")` → 5 results, 4 KnowledgeItems
2. `extract_competitor_profile("EvolutionIQ")` → CompetitorProfile
3. `extract_competitor_profile("Sixfold AI")` → CompetitorProfile
4. `search_web("insurance claim automation regulation HIPAA")` → adds 2 KnowledgeItems, opens 1 new gap (regulatory)
5. `compare_two_entities("EvolutionIQ", "Sixfold AI", [...])` → partial DifferentiationMatrix
6. `flag_risks(...)` → RiskMatrix
7. `validate_claim("Sixfold has $15M Series A", evidence=[...])` → confidence bumps
8. `identify_market_gaps([...])` → resolves last open gap
9. confidence = 0.88, gaps = 0 → agent emits `chosen_tool="stop"`
10. Synthesis: `generate_swot` → `generate_diff_matrix` → `generate_risk_matrix` → `generate_investor_memo` → `FinalReport`

A different input would produce a different sequence — that's the point.

---

## 12. Dependencies (`requirements.txt`)

```
mcp
pydantic>=2
openai
google-genai
google-search-results
streamlit
python-dotenv
httpx
tenacity
```

## 13. Environment (`.env.example`)

```
OPENAI_API_KEY=
GOOGLE_API_KEY=
SERPAPI_API_KEY=
```

---

## 14. Build Order (Todos)

1. `pydantic_models.py` — all models above
2. `tools_impl.py` — real implementations (SerpAPI search + LLM-backed analytical tools)
3. `mcp_server.py` — register tools over stdio
4. `mcp_client.py` — stdio client + dual tool-schema generation
5. `llm_providers.py` — Gemini + OpenAI with tracing + tenacity fallback
6. `agent.py` — autonomous loop with self-stopping
7. `app.py` — Streamlit UI with live event streaming
8. `requirements.txt`, `.env.example`, `README.md` — run instructions (`streamlit run app.py`)
