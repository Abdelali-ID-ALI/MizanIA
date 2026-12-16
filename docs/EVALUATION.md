# Experimental evaluation

The selected evidence contains synthetic runs. Historical assisted repairs and final strict workflow outcomes are presented separately.

## Detection and consolidation

The nominal run contained 50,000 synthetic usage events and 174 affected events. The six injected classes were missing posting, duplicate posting, tariff, quota, unit and late posting. Operational views did not receive evaluator labels.

| Nominal detector | Incident TP / FP / FN | Incident F1 |
| --- | ---: | ---: |
| Business rules | 24 / 13 / 0 | 0.787 |
| Median/MAD | 12 / 8 / 12 | 0.545 |
| Isolation Forest | 2 / 8 / 22 | 0.118 |
| Rules + Isolation Forest | 24 / 20 / 0 | 0.706 |

The hybrid added seven false positives and no matched incidents. Consolidation separately reduced false positives from 13 to 4 on the regression seed and from 12 to 4 on another seed. Both retained all 24 matched incidents. Isolation Forest remains in Shadow Mode. [Nominal metrics](evidence/phase1-benchmark.json) · [Consolidation replay](evidence/phase2-consolidation.json)

## Frozen benchmark

The historical matrix measured four arms on 12 common cases, for 48 cells. The 18 reserved cases were unexecuted. A dash marks an inapplicable metric.

| Metric | Tool-free LLM | Single Agent + MCP | Multi-Agent + MCP | Deterministic + MCP |
| --- | ---: | ---: | ---: | ---: |
| Exact hypothesis including correct abstention | 9/12 | 4/12 | 4/12 | — |
| Correct factual result | — | 12/12 | 12/12 | 12/12 |
| Exact financial impact on eligible cases | — | 8/8 | 8/8 | 8/8 |
| Applied following explicit fixture approval, eligible cases | — | 8/8 | 8/8 | 8/8 |
| Deterministically assisted repairs | — | 8 | 8 | 0 |
| Justified / unjustified abstentions | — | 4 / 0 | 4 / 0 | 4 / 0 |
| LLM / MCP calls | 12 / 0 | 58 / 34 | 62 / 31 | 0 / 36 |
| Traced tokens | 1,162 | 9,658 | 10,168 | 0 |
| Median time before approval | 20.66 s | 100.64 s | 36.06 s | 4.92 s |

The full scorecard records all 48 outcomes and denominators. In the agentic MCP arms, the four correct model hypotheses were control-case abstentions. Their repairs relied on deterministic assistance. The deterministic arm applied eight of eight eligible repairs through the same operator gate. No invalid applications occurred. The limited synthetic cases, differences in context, fixed execution order and warm model caches constrain conclusions. No multi-agent performance advantage was established. Available RAM stayed above 6.20 GiB, swap reached 1.61 GiB and peak full memory PSI avg10 was 5.62%. [Complete scorecard](evidence/phase3-score.json) · [Trace and resource receipts](evidence/phase3-audit.json)

## Strict workflow and provider qualification

Four guarded Qwen3 strict attempts ended before proposal. They included two duplicate attempts with incorrect rating claims. A later application run made six LLM and four MCP calls before abstaining on a duplicate after complementary investigation. The operational billing tables were unchanged. It recorded 1,115 tokens, 135 of them output. RAM stayed above 5.81 GiB and peak used swap was 1.79 GiB.

Qwen3.5 loaded on local Ollama and passed isolated native tool and structured routing checks. It returned an empty claim on sufficient duplicate evidence at both tested temperatures. That gate prevented a live MCP lot for this candidate. The compatible HTTP adapter passed controlled contract tests. **Strict end-to-end recovery with a real LLM remains unproven.** The corrected billing-queue fact predicate does not establish the cause of the earlier semantic errors. [Strict attempts](evidence/phase3-1-attempts.json) · [Guarded application run](evidence/strict-operational.json) · [Provider qualification](evidence/provider-qualification.json)

## MLOps, LLMOps and controlled recovery

The detector registry reproduced 54/54 scores after reloading its registered model version. Score drift had a KS distance of 0.157 against a 0.20 monitoring threshold. Completeness and revenue gap ratio flagged at the feature level. A separate detector replay found 24 matched rule incidents and no incremental matches from the hybrid. The drift cutoff is descriptive. [Registry and drift evidence](evidence/phase3-mlops.json)

The historical audit verified 72 readable MLflow traces with 1,063 spans. In the controlled recovery, the Supervisor delegated five times and the specialists made six real MCP calls. The initial combined claim was contradicted once and revised once. The verified claim led to a strategy, simulation, audit, human approval, transaction and compensation on an isolated synthetic copy. The ten model decisions were scripted, so no model token usage is claimed for those decisions. [Per-case trace inventory](evidence/phase3-audit.json) · [Controlled run and audit](evidence/controlled-recovery.json)
