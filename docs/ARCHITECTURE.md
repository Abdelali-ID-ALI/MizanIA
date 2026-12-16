# Architecture

The Supervisor delegates within bounded routes. Reconciliation handles lineage, causal analysis handles hypotheses, finance handles monetary exposure and strategy, and audit checks the candidate repair. The roles share one model per investigation and communicate through persistent graph state. The [global architecture](../README.md#architecture-at-a-glance) shows the system boundary.

## Telecom billing chain

```mermaid
flowchart LR
    Net["Network: raw usage and time"] --> Med["Mediation: normalized quantity or rejection"]
    Med --> Rate["Rating: tariff, quota and rated cents"]
    Rate --> Bill["Billing: posting date, count and billed cents"]
    Med --- Unit["Unit discrepancy"]
    Rate --- Pricing["Tariff or quota discrepancy"]
    Bill --- Posting["Missing, duplicate or late posting"]
    Net --> Journal["Scoped pipeline journals"]
    Med --> Journal
    Rate --> Journal
    Bill --> Journal
```

Independent rating reconstructs reference amounts from source data. Consolidation groups related alerts by stable identity, deduplicates them and accounts for a financial event once per view. Rules dispatch operational incidents. Isolation Forest scores daily plan aggregates in Shadow Mode. Shadow-only alerts cannot initiate recovery.

## Multi-agent architecture

```mermaid
flowchart LR
    Sup["Supervisor: choose eligible action"] --> Rec["Revenue Reconciliation: collect lineage or logs"]
    Sup --> Cause["Root Cause Analysis: form or revise operational claims"]
    Sup --> Fin["Financial Impact & Recovery: quantify and propose strategy"]
    Sup --> Audit["Audit & Compliance: review simulation"]
    Rec --> State["Shared scope, proofs and decisions"]
    Cause --> State
    Fin --> State
    Audit --> State
    State --> Sup
    Rec --> MCP["Deterministic MCP tools"]
    Cause --> MCP
    Fin --> MCP
    MCP --> State
    State --> Verify["Independent verifier and transaction gate"]
```

The Supervisor model chooses between eligible routes when there is a choice. The graph routes directly when the state allows a single specialist. Tool selection uses native, allowlisted calls with typed arguments. Role-specific instructions are in [the graph](../mizania/agents/graph.py). The causal role receives labeled reference and observed fields and selected journals. Independent findings are reserved for verification.

| MCP tool | Scoped result |
| --- | --- |
| `reconcile_chain` | Comparison of quantity, tariff, quota, amounts and posting facts |
| `inspect_logs` | Processing journals within the evaluation clock |
| `inspect_schema` | Lineage, units and timing |
| `quantify_impact` | Exposure at the due date and investigation clock |
| `simulate_repair` | Verified before and after data in an isolated copy |

MCP uses stdio. Scope is passed by the application. Native calls take no model-supplied event identifiers or mutation parameters.

## Investigation workflow

```mermaid
flowchart TD
    Init["Scoped incident or controlled input"] --> Sup{"Supervisor and eligible routes"}
    Sup -->|lineage needed| Rec["Reconcile through MCP"]
    Rec --> Sup
    Sup --> Cause["Gather evidence and form or revise a hypothesis"]
    Cause --> Compare{"Independent event and family checks"}
    Compare -->|gap or contradiction| Review{"Bounded complementary collection available?"}
    Review -->|yes| Sup
    Review -->|no| End["Abstain or fail without a new proposal"]
    Compare -->|verified| Sup
    Sup -->|verified claim| Fin["Quantify impact, simulate and verify strategy"]
    Fin --> Sup
    Sup -->|verified simulation| Audit["Specialist audit"]
    Audit -->|recheck and evidence changed| Sup
    Audit -->|reject or no new evidence| End
    Audit -->|accept| Fresh["Fresh independent simulation and scope validation"]
    Fresh --> Gate{"Persisted, version-bound human decision"}
    Gate -->|reject| Rejected["Record rejection"]
    Gate -->|approve| Apply["Revalidate and apply transaction at most once"]
    Apply --> Comp["Optional guarded compensation"]
    Sup -->|stop or exhausted budget| End
    Fin -->|invalid strategy or proofs| End
    Fresh -->|invalid or stale proof| End
```

LangGraph persists scope, proofs, hypotheses, review history, role decisions, transitions and status. Time, model calls, tools, rounds and output tokens are bounded. Malformed or unsupported decisions can end the investigation without a proposal. A verified agent-authored family is an operational finding. The technical cause remains unknown. Approval binds the proposal ID and source version. The transaction revalidates before applying. Compensation checks the applied state before restoring the prior business values.

## LLM provider architecture

```mermaid
flowchart LR
    Prompt["Role prompt, tool set or JSON schema"] --> Contract["DecisionProvider"]
    Config["Model, endpoint, generation settings, timeout and caps"] --> Contract
    Contract --> Local["Ollama through LangChain"]
    Local --> Qwen3["Qwen3 4B"]
    Local --> Qwen35["Qwen3.5 4B"]
    Contract --> HTTP["OpenAI-compatible Chat Completions"]
    Local --> Reply["Normalized native calls, structured replies, usage and errors"]
    HTTP --> Reply
    Reply --> Verify["Local decision validation and proof checks"]
```

Select a local model in the operator UI or use a provider settings file with the strict CLI. Continuations use the saved deadline and provider settings. Controlled HTTP tests covered the optional adapter, including incompatible capabilities, errors and reported token limits. No external provider was run. [Provider configuration](INSTALLATION.md#optional-openai-compatible-endpoint)

## Application and deployment

```mermaid
flowchart LR
    subgraph Web["Native web processes or Docker Compose"]
        UI["Streamlit"] --> API["FastAPI on loopback"]
    end
    API --> Queue["Persistent SQLite job queue"]
    Queue --> Worker["Native single worker and independent watchdog"]
    Worker --> Graph["LangGraph"]
    Graph --> MCP["MCP stdio child"]
    Graph --> Ollama["Project-local Ollama for real cases"]
    Graph <--> Checkpoints["SQLite checkpoints"]
    MCP --> Business["Operational SQLite or isolated controlled copy"]
    API --> Business
    Graph --> Tracking["Local MLflow tracking and registry"]
    API --> Tracking
    Vol["Persistent workspace and Compose bind volume"] --- Queue
    Vol --- Checkpoints
    Vol --- Business
    Vol --- Tracking
```

The worker owns one active slot. FastAPI exposes progress, verified simulation and operator decisions. Streamlit separates the architecture from recorded transitions. MLflow stores decision and tool spans and reported usage where available. The controlled mode copies synthetic business data into a separate directory with its own checkpoint and tracking stores. Recreating the web containers preserves the workspace and leaves model lifecycle and the watchdog with the native worker.
