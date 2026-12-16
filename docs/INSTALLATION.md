# Installation and operation

## Prerequisites

Use Linux x86-64, Python 3.11 and uv. The lock file targets that platform. Docker Compose is optional for the web services. The real model path additionally uses local Ollama, curl, tar, zstd and bubblewrap. For CPU inference, start on a 16 GiB-class host with at least 3 GiB RAM available throughout execution. This is a practical starting point informed by local measurements, not a minimum certified for other workloads. The watchdog stops a run below 3 GiB available RAM or above 4 GiB used swap.

## Recreate operational and controlled data

```sh
uv sync --locked --python 3.11
.venv/bin/python -m mizania.app.setup --bootstrap
```

The bootstrap seeds the operational fixture using `configs/phase2-validation.json`, trains a local detector, consolidates incidents and publishes Isolation Forest scores in Shadow Mode. It regenerates the first seven cases of `configs/phase3.json` so the selected combined case preserves its original generation order. Only case 07 becomes the controlled input. Generated evaluator labels stay in the temporary generation workspace and are absent from the installed application stores. An existing initialized workspace is reused. Choose a new `MIZAN_APP_DATA` directory for a clean run rather than deleting an earlier run.

The default application directory is `.runtime/phase4`. The worker keeps an operational SQLite store, a durable job queue, and separate checkpoints and MLflow tracking. Each controlled run gets a fresh fixture copy. To install existing operational inputs instead, use `python -m mizania.app.setup --operations INPUT_DIRECTORY --demo CASE_DIRECTORY`. An existing MLflow registry database can be copied for inspection with `--registry TRACKING_DIRECTORY`. Bootstrap alone creates detector scores and local metadata. The published historical registry runs and drift reports are available in the app's frozen evidence pane.

## Start and stop

Run these in separate terminals from the repository root:

```sh
.venv/bin/python -m mizania.app.worker
.venv/bin/python -m uvicorn mizania.app.api:app --host 127.0.0.1 --port 18762
.venv/bin/python -m streamlit run mizania/app/ui.py --server.address 127.0.0.1 --server.port 18763 --server.headless true --browser.gatherUsageStats false
```

Open [Streamlit](http://127.0.0.1:18763) or [FastAPI docs](http://127.0.0.1:18762/docs). The API is for a trusted local operator. Keep both interfaces bound to loopback. Stop the UI, API and worker with Ctrl+C. Stopping an active guarded run via the worker lets the watcher write a shutdown receipt. Restarting the services reuses the job and business state in the same workspace.

### Docker Compose web services

Keep the worker native on the same host. Compose runs FastAPI and Streamlit on the host's loopback network. Do not start the native web services simultaneously because they use the same ports.

```sh
MIZAN_UID=$(id -u) MIZAN_GID=$(id -g) docker compose -f compose.phase4.yaml up --build -d --wait
docker compose -f compose.phase4.yaml down
```

Set `MIZAN_RUNTIME` to the same workspace used by the worker's `MIZAN_APP_DATA` when overriding the default. The API container mounts that workspace as a persistent bind volume. Compose restart, recreation and `down` preserve the data. The worker owns the local model service and independent memory watcher. The reproducible dependency lock is shared by the native and container installations.

## Optional real Ollama run

The controlled demo requires no model. To enable real investigations, install the pinned CPU-capable Ollama bundle if it is absent and provision only the model you intend to test:

```sh
bash scripts/install-ollama.sh
bash scripts/ollama-local.sh
```

In a second terminal run one of these commands, according to the selected local model:

```sh
.runtime/ollama/bin/ollama pull qwen3:4b-instruct
.runtime/ollama/bin/ollama pull qwen3.5:4b-q4_K_M
```

The installer verifies the archive digest. Ollama verifies registry layer digests on pull. Stop the temporary Ollama provisioning service with Ctrl+C before submitting a job. The worker verifies that the chosen local tag exists and launches and stops Ollama for each real investigation. Use **Operational · local Ollama** in the UI and choose an existing rule incident and a provisioned model. Ollama runs CPU-only with two threads, one loaded model, one request slot and a context of at most 4096. Job records and hardware receipts stay under the ignored workspace.

## Optional OpenAI-compatible endpoint

This interface is available through the strict CLI, rather than the web worker's local-model selector. Use the existing provider schema and budget. The key is read from the named environment variable.

```json
{
  "provider": "openai_compatible",
  "model": "configured-model",
  "endpoint": "https://provider.example/v1",
  "api_key_env": "MIZAN_LLM_API_KEY",
  "allow_external": true,
  "temperature": 0.0,
  "context": 4096,
  "timeout": 55.0,
  "output_limit": 768,
  "tool_calling": true,
  "structured_outputs": true
}
```

```sh
.venv/bin/python -m mizania.agents.run WORKSPACE/operations THREAD_ID --incident INCIDENT_ID --llm-config SETTINGS.json
```

A compatible endpoint must support non-streaming Chat Completions, one native tool call, schema-constrained JSON, request output limits and token usage. A resumed thread uses its persisted settings and deadline. For a loopback endpoint leave `allow_external` false. Enabling an external HTTPS URL can transmit evidence included in prompts. Obtain data authorization before enabling it. No external-provider run is part of the demonstrated evidence.

## Tests

```sh
.venv/bin/python -m pytest -q
docker compose -f compose.phase4.yaml config --quiet
```

The public suite contains model-free deterministic checks, controlled HTTP contracts, synthetic evaluation tests and real local MCP integration. An actual Ollama investigation is separate from the suite. The CI workflow defines local integration jobs. It has not run on a remote repository for this candidate.
