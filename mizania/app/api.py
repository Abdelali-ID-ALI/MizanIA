"""Local operator API for strict investigations and guarded corrections."""
import json
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from mizania.agents import transactions
from mizania.agents.contracts import HumanDecision
from mizania.agents.domain import investigation_scope
from mizania.agents.run import run
from mizania.data import connect
from mizania.evaluation.worker import save

from . import read, store


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["operational","controlled"] = "operational"
    incident: str | None = Field(default=None, pattern=r"^[0-9a-f]{24}$")
    model: Literal["qwen3:4b-instruct","qwen3.5:4b-q4_K_M"] = store.MODELS[0]


class Job(BaseModel):
    id: str
    mode: Literal["operational","controlled"]
    model: str | None
    incident: str | None
    status: str
    created: float
    error: str | None


class Progress(Job):
    state: dict
    next_agents: tuple[str,...]
    pending_human: bool
    watchdog: dict | None = None
    trace_ids: dict[str,str]


def create_app(root: Path | None = None):
    root = root or store.root_dir()
    operation = root/"operations"/"operations.sqlite"

    @asynccontextmanager
    async def lifespan(app):
        store.initialize(root)
        yield

    app = FastAPI(title="MizanIA Operator API", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=["127.0.0.1","localhost","[::1]"])

    @app.exception_handler(KeyError)
    async def missing(_, exc):
        return JSONResponse(status_code=404,content={"detail":"Resource not found"})

    @app.exception_handler(ValueError)
    async def conflict(_, exc):
        return JSONResponse(status_code=409,content={"detail":str(exc)})

    @app.exception_handler(sqlite3.OperationalError)
    async def unavailable(_, exc):
        return JSONResponse(status_code=503,content={"detail":"The local database is temporarily unavailable"})

    @app.middleware("http")
    async def local_writes(request: Request, call_next):
        if request.method in ("POST","PUT","DELETE","PATCH"):
            if request.headers.get("origin") or request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse(status_code=403,content={"detail":"Use the local operator client"})
        return await call_next(request)

    def operations():
        if not operation.is_file():
            raise HTTPException(503,"Operational data is missing. Initialize the workspace.")
        return operation

    @app.get("/health")
    def health():
        with connect(operations()) as db:
            db.execute("SELECT 1 FROM configuration LIMIT 1").fetchone()
        with connect(root/"jobs.sqlite") as db:
            db.execute("SELECT 1 FROM jobs LIMIT 1").fetchone()
        return {"status":"ok","active_investigation":store.active(root)}

    @app.get("/kpis")
    def kpis():
        return read.kpis(operations())

    @app.get("/incidents")
    def incident_list(mode: Literal["rules","shadow","all"]="all", family: str | None=None,
                      query: str="", status: str | None=None, min_priority: int=Query(0,ge=0,le=100),
                      limit: int=Query(100,ge=1,le=500), offset: int=Query(0,ge=0)):
        rows = [row for row in read.incidents(operations()) if
                (mode=="all" or row["method"]==mode) and (family is None or family in row["symptoms"])
                and (status is None or row["status"]==status) and row["priority"]>=min_priority
                and (not query or query.casefold() in " ".join(
                     [row["id"],*row["symptoms"],*map(str,row["events"])]).casefold())]
        return {"total":len(rows),"items":rows[offset:offset+limit]}

    @app.post("/investigations", status_code=202, response_model=Job)
    def start(body: Start):
        if body.mode=="operational":
            with connect(operations()) as db:
                investigation_scope(db,[body.incident] if body.incident else [])
        elif body.incident or not (root/"demo-fixture"/"request.json").is_file():
            raise store.Conflict("Controlled mode uses its installed fixture only")
        return store.enqueue(root, body.mode, body.incident, body.model if body.mode=="operational" else None)

    @app.get("/investigations", response_model=list[Job])
    def history(limit: int=Query(50,ge=1,le=200)):
        return store.list_jobs(root,limit)

    def progress(job_id):
        record = store.job(root, job_id)
        path = store.folder(root, record)
        state = store.checkpoint(root, record)
        initial = store.receipt(path/"start.json") or {}
        final = store.receipt(path/"decision-result.json") or {}
        values = initial | final | (state.values if state else {})
        traces = {label:item["trace_id"] for label,item in (("Investigation",initial),("Decision",final))
                  if item.get("trace_id")}
        proposal = values.get("proposal")
        if proposal:
            with connect(store.data_root(root, record)/"operations.sqlite") as db:
                stored = db.execute("SELECT status FROM correction_proposals WHERE id=?",
                                    (proposal["proposal_id"],)).fetchone()
            if stored:
                values["transaction_status"] = stored[0]
        logs = sorted(path.glob("watchdog-*/real.memory.jsonl"))
        watchdog = None
        if logs:
            with logs[-1].open() as stream:
                last = list(stream)[-1:]
            if last:
                watchdog = json.loads(last[0])
        return record | {"state":values,"next_agents":state.next if state else (),
                         "pending_human":bool(state and state.interrupts),"watchdog":watchdog,"trace_ids":traces}

    @app.get("/investigations/{job_id}", response_model=Progress)
    def detail(job_id: str):
        return progress(job_id)

    @app.get("/investigations/{job_id}/simulation")
    def simulation(job_id: str):
        state = progress(job_id)["state"]
        if not state.get("proposal"):
            raise HTTPException(404,"No verified proposal")
        return {"proposal":state["proposal"],"simulation":state["simulation"],"impact":state["impact"]}

    @app.post("/investigations/{job_id}/decision")
    def decide(job_id: str, decision: HumanDecision):
        record = store.job(root,job_id)
        path = store.folder(root,record)
        if record["status"]!="completed":
            raise store.Conflict("An investigation must complete before a decision")
        with store.lock(root/"operator.lock"):
            state = store.checkpoint(root,record)
            proposal = state.values.get("proposal") if state else None
            if not proposal or (decision.proposal_id,decision.version)!=(proposal["proposal_id"],proposal["version"]):
                raise store.Conflict("Approval identity or version mismatch")
            prior = state.values.get("human")
            if prior and prior!=decision.model_dump():
                raise store.Conflict("A different human decision is already recorded")
            data = store.data_root(root,record)
            if not state.next and prior:
                return progress(job_id)["state"]
            output = run(data,job_id,decision=decision)
            save(path/"decision-result.json",output)
            return output

    @app.post("/investigations/{job_id}/compensation")
    def compensate(job_id: str, decision: HumanDecision):
        record = store.job(root,job_id)
        path = store.folder(root,record)
        if not path.exists():
            raise store.Conflict("No investigation result")
        with store.lock(root/"operator.lock"):
            state = progress(job_id)["state"]
            p = state.get("proposal")
            if not decision.approve or not p or (decision.proposal_id,decision.version)!=(p["proposal_id"],p["version"]):
                raise store.Conflict("Explicit compensation confirmation must match the proposal and version")
            return {"status":transactions.compensate(store.data_root(root,record)/"operations.sqlite",p["proposal_id"])}

    @app.get("/audit")
    def audit(job_id: str | None=None):
        if job_id:
            record = store.job(root,job_id)
            path = store.data_root(root,record)/"operations.sqlite"
            if not path.is_file():
                raise HTTPException(404,"Investigation store is not ready")
            result = read.audit(path)
            p = progress(job_id)["state"].get("proposal")
            result["corrections"] = [row for row in result["corrections"] if p and row["pid"]==p["proposal_id"]]
            return result
        return read.audit(operations())

    @app.get("/models")
    def models():
        history = read.EVIDENCE/"phase3-mlops.json"
        tracking = root/"registry"/"mlflow.sqlite"
        registered = []
        if tracking.is_file():
            client = MlflowClient(tracking_uri="sqlite:///"+str(tracking),registry_uri="sqlite:///"+str(tracking))
            registered = [{"name":item.name,"version":item.version,"run_id":item.run_id,"tags":item.tags}
                          for item in client.search_model_versions()]
        return {"operational_models":store.MODELS,"shadow_mode":True,"versions":registered,
                "frozen_detector":json.loads(history.read_text()),"scores":store.receipt(root/"operations"/"scores.json")}

    @app.get("/investigations/{job_id}/traces/{trace_id}")
    def trace(job_id: str, trace_id: str):
        record = store.job(root,job_id)
        path = store.folder(root,record)
        tags = [(store.receipt(path/name) or {}).get("trace_id") for name in ("start.json","decision-result.json")]
        if trace_id not in tags:
            raise HTTPException(404,"Unknown investigation trace")
        tracking = store.data_root(root,record)/"phase2_tracking"/"mlflow.sqlite"
        try:
            trace = MlflowClient(tracking_uri="sqlite:///"+str(tracking)).get_trace(trace_id)
        except MlflowException as exc:
            raise HTTPException(404,"Trace unavailable") from exc
        if trace is None:
            raise HTTPException(404,"Trace unavailable")
        return trace.to_dict()

    @app.get("/benchmark")
    def benchmark():
        phase1 = json.loads((read.EVIDENCE/"phase1-benchmark.json").read_text())
        phase2 = json.loads((read.EVIDENCE/"phase2-1-live.json").read_text())
        frozen = json.loads((read.EVIDENCE/"phase3-score.json").read_text())
        strict = json.loads((read.EVIDENCE/"phase3-1-attempts.json").read_text())
        attempts = [{"case":a["case"],"status":a["result"]["start"]["status"],
                     "diagnosis":a["result"]["start"].get("diagnosis"),
                     "abstention":a["result"]["start"].get("abstention")} for a in strict["attempts"]]
        return {"phase1":{"volumes":phase1["volumes"],"incident_metrics":{
                    name:method["incidents"] for name,method in phase1["comparisons"].items()}},
                "phase2_1":phase2["summary"],
                "phase3":{key:frozen[key] for key in ("common","not_executed","summary")},
                "phase3_1_attempts":attempts,
                "phase3_2":"Qualification stopped before live MCP investigations",
                "limitations":"Frozen synthetic cases, fixed arm order, and historical deterministic assistance. "
                              "No benchmark evidence of strict live resolution."}

    return app


app = create_app()
