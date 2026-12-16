# MizanIA — Multi-Agent Telecom Revenue Assurance Platform

**Intelligent Revenue. Trusted Data.**

MizanIA is a reproducible engineering demonstrator for telecom billing assurance. It simulates usage from Network through Mediation, Rating and Billing, then gives a local operator a way to investigate discrepancies and review version-bound corrections. The focus is how a multi-agent system handles evidence, disagreement, state and authority over financial records.

## What the project demonstrates

| Capability | Implementation |
| --- | --- |
| Business and data layer | Seeded synthetic usage, integer-cent accounting, six discrepancy families, consolidated and prioritized incidents |
| Strict multi-agent engine | LangGraph Supervisor and four specialists, dynamic tool selection, scoped MCP evidence, conditional delegation, revision and abstention |
| Governance | Independent evidence and simulation verification, persistent checkpoints, explicit approval or rejection, idempotent application, stale-version protection and audited compensation |
| Provider portability | LangChain with local Ollama for Qwen3 4B and Qwen3.5 4B. An optional OpenAI-compatible adapter is exercised with controlled HTTP responses |
| Application and operations | FastAPI, five Streamlit workspaces, SQLite, MLflow, Docker Compose and a targeted Pytest/CI suite |

## Architecture at a glance

```mermaid
flowchart LR
    Data["Synthetic telecom data<br/>Network → Mediation → Rating → Billing"] --> Detection["Business rules<br/>Isolation Forest in Shadow Mode"]
    Detection --> Incidents["Incident management"]
    Incidents --> Engine["Strict multi-agent workflow"]
    Engine --> Tools["Scoped MCP: facts, impact, simulation"]
    Tools --> Data
    Engine --> Provider["LLM provider interface"]
    Engine <--> State["Shared state and checkpoints"]
    Engine --> Verify["Independent safety verification"]
    Verify --> Human["Version-bound human approval"]
    Human --> Recovery["Transactional correction and compensation"]
    Recovery --> Data
    Engine --> Tracking["MLflow"]
    UI["Streamlit"] --> API["FastAPI"]
    API --> Engine
    API --> Data
    API --> Tracking
```

The Supervisor chooses among eligible specialist actions. Revenue Reconciliation gathers evidence, Root Cause Analysis formulates and revises operational hypotheses, Financial Impact & Recovery proposes a strategy against impact and simulated results, and Audit & Compliance reviews the evidence before the write gate. MCP runs as a real stdio service. Deterministic tools compute facts, checks and simulations. The strict workflow requires verified agent-authored claims before it can propose a correction. [Architecture and decision contracts](docs/ARCHITECTURE.md)

## Results in context

- In the nominal 50,000-event detector run, business rules matched 24 incidents. Adding Isolation Forest produced seven more false positives and zero additional matches. Isolation Forest remains in Shadow Mode.
- The historical 12-case comparison evaluated four architectures. The Single and Multi-Agent arms each applied eight approved repairs with deterministic assistance. The deterministic arm also applied eight. These results provide no evidence of a multi-agent advantage on that lot.
- **Strict end-to-end recovery with a real LLM remains unproven.** Qwen3 investigations reached MCP and safely abstained. Qwen3.5 loaded and passed its isolated tool and structured-output checks, then abstained on sufficient duplicate evidence before live investigation.
- The **controlled demonstration** recorded five delegations, six real MCP calls, one contradiction and one hypothesis revision. The scripted agent decisions led to independent verification, explicit approval, transaction and compensation on an isolated synthetic database.

[Evaluation, complete 48-cell scorecard and selected evidence](docs/EVALUATION.md)

![Revenue Assurance Overview running on synthetic data](docs/images/revenue-overview.png)

## Start the controlled demo

On Linux x86-64 with Python 3.11 and uv, run from the repository root:

```sh
uv sync --locked --python 3.11
.venv/bin/python -m mizania.app.setup --bootstrap
```

Start these in three terminals. This demo needs neither Ollama nor model weights.

```sh
.venv/bin/python -m mizania.app.worker
.venv/bin/python -m uvicorn mizania.app.api:app --host 127.0.0.1 --port 18762
.venv/bin/python -m streamlit run mizania/app/ui.py --server.address 127.0.0.1 --server.port 18763 --server.headless true --browser.gatherUsageStats false
```

Open [Streamlit](http://127.0.0.1:18763) and choose **Multi-Agent Investigation & Recovery → Controlled · scripted decisions**. Queue the investigation, inspect the revision and simulation, then decide whether to approve. FastAPI exposes [the local API reference](http://127.0.0.1:18762/docs). Stop each terminal with Ctrl+C. [Walkthrough and interview guide](docs/DEMONSTRATION.md) · [Installation, Compose, provider setup and tests](docs/INSTALLATION.md)

## Repository structure

| Path | Responsibility |
| --- | --- |
| `mizania/` | Telecom simulator, financial rules, consolidation, local detector and evaluation |
| `mizania/agents/` | Provider adapters, conditional graph, MCP contracts and transactions |
| `mizania/app/` | Operator API, persisted queue, host worker and Streamlit |
| `gate0/` | Shared local tracing, Ollama and MCP client helpers |
| `configs/`, `scripts/` | Reproducible inputs, provider examples and guarded local execution |
| `tests/`, `.github/workflows/` | Deterministic and integration checks |
| `docs/evidence/` | Selected synthetic evaluation results and run receipts |

## Limitations and next steps

The benchmark uses a small synthetic lot and a fixed execution order. The strict verifier blocks unsupported diagnoses, and demonstrated operational families do not identify deep technical causes. The compatible HTTP adapter has no live external-provider validation. The app is designed for a trusted local operator. Production readiness would require identity and access controls, privacy and retention controls, operational data validation, and broader independent evaluation. An alternate model would require measured validation with the same safety boundary.

## License

The project's redistribution license is pending owner approval. Third-party dependencies and model artifacts retain their own terms. [Third-party components](docs/THIRD_PARTY.md)
