# Demonstration guide

Use the [model-free bootstrap and startup commands](INSTALLATION.md). The five Streamlit areas cover financial exposure, operational rule incidents and shadow signals, multi-agent investigation and recovery, model and trace observability, and frozen benchmarks and audit.

## Controlled investigation

1. Open **Multi-Agent Investigation & Recovery**, select **Controlled · scripted decisions**, then queue the investigation. The worker copies the fixed combined missing-posting and tariff case into a new isolated workspace.
2. Compare **Architecture and roles** with **Recorded execution**. Expect five Supervisor delegations, including two scripted route selections, and six real MCP calls. The initially incorrect quota claim is contradicted by independent controls. Complementary evidence supports a revised tariff claim alongside the missing posting.
3. Open the hypotheses, contradiction, structured decisions and proof sections. Review financial impact and the verified simulation. The operator's approval step requires the pending proposal and its source version.
4. Choose **Approve and apply**. View the human and transaction steps and the transaction audit. Use **Confirm compensation** and **Apply compensation** to exercise the guarded reversal. A fresh controlled run allows the rejection path to be tested without reusing the approved proposal.
5. In **MLOps & LLMOps**, select the controlled investigation to inspect per-agent telemetry and retrieve the investigation or decision trace. Scripted decisions have no measured model token usage.

Agent decisions are scripted for this walkthrough. LangGraph, scoped MCP calls, independent verification, persisted state, approval and transactional writes are the real components. Changes are confined to that run's synthetic copy.

[Pending controlled investigation](images/controlled-investigation.png) · [Applied controlled decision](images/controlled-approval.png) · [Model and drift workspace](images/agent-telemetry.png) · [Historical benchmark](images/historical-benchmark.png)

## Real investigation

After [provisioning a local model](INSTALLATION.md#optional-real-ollama-run), choose a rule incident from **Incident Management**. Paste its ID into **Operational · local Ollama**, select an installed tag and queue the job. The worker starts the local watchdog. A verified claim can progress to simulation; a contradiction, unsupported hypothesis or exhausted budget can end in abstention with proofs and errors retained. A real-model end-to-end repair remains unproven in the recorded experiments.

## Three to five minute presentation

| Time | Focus |
| --- | --- |
| 0:00–0:45 | Show expected and billed amounts. Explain loss, overcharge and the difference between rule incidents and observational shadow signals. |
| 0:45–1:30 | Show the architecture and five roles. Explain scoped MCP tools and shared checkpoints. |
| 1:30–2:45 | Walk through the controlled claim, contradiction, complementary collection, verified revision and simulation. Label the scripted decisions up front. |
| 2:45–3:30 | Approve the isolated repair, read its audit and explain stale-version checks and compensation. |
| 3:30–4:30 | Show provider switching, MLflow and the benchmark. Describe deterministic assistance in the old benchmark and safe abstention in the strict live run. Discuss the need for independent evaluation before production. |

For additional screenshots, run the same local walkthrough and capture the desired Streamlit tab in your browser after the actual state is visible. Use only the synthetic workspace and review the image for local identifiers before sharing.
