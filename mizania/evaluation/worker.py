"""Run one frozen operational case without reading evaluator labels."""
import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from gate0.llm import MODEL, measured, model
from gate0.tracking import configure, mlflow
from mizania.agents.contracts import Diagnosis, EvaluationIntake, HumanDecision
from mizania.agents.graph import build
from mizania.agents.run import run
from mizania.data import connect

ARMS = ("llm_only","single","multi","deterministic")


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def blind(root, thread, request):
    configure(root/"phase2_tracking","phase3-triage")
    mlflow.langchain.autolog(log_traces=True)
    prompt = ("Triage a telecom billing report from the given rule signals. Propose a tentative billing family. "
              "Use unknown when there is no support. For multiple families list each candidate. "
              "C refers to the given intake only. Rule signals by event: "+json.dumps(request.triggers))
    with mlflow.start_span(name="Tool-free triage") as span:
        span.set_inputs({"investigation.id":thread,"request":request.model_dump()})
        span.set_attributes({"model.name":MODEL,"model.threads":2,"model.context":4096,
                             "prompt.version":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
        result={"investigation_id":thread,"llm_calls":1,"mcp_calls":0,"measurements":[]}
        try:
            msg, metrics = measured(model(timeout=min(55,request.budget.seconds),num_thread=2,
                                          num_predict=min(96,request.budget.tokens)).bind(
                stream=False,format=Diagnosis.model_json_schema()),prompt)
            result["measurements"].append(metrics)
            result["hypothesis"]=Diagnosis.model_validate_json(msg.content).model_dump()
            result["status"]="triage"
        except Exception as exc:
            result.update(status="error",errors=[f"{type(exc).__name__}: {str(exc)[:300]}"])
        tid=span.trace_id
        span.set_outputs(result)
    mlflow.flush_trace_async_logging()
    trace=mlflow.get_trace(tid)
    if trace is None:
        raise RuntimeError("Tool-free MLflow trace could not be read")
    return result | {"trace_id":tid,"trace_tokens":trace.info.token_usage}


def current_state(root, thread):
    checkpoints=root/"phase2_checkpoints.sqlite"
    if not checkpoints.exists():
        return None
    with SqliteSaver.from_conn_string(str(checkpoints)) as saver:
        state=build(root/"operations.sqlite",saver).get_state({"configurable":{"thread_id":thread}})
        return state if state.values else None


def audit(root, start):
    proposal=start.get("proposal")
    if not proposal:
        return []
    with connect(root/"operations.sqlite") as db:
        return [dict(row) for row in db.execute(
            "SELECT action,detail FROM correction_audit WHERE pid=? ORDER BY rowid",(proposal["proposal_id"],))]


def run_arm(source, output, arm, request):
    folder=output/arm
    folder.mkdir(parents=True,exist_ok=True)
    result=folder/"result.json"
    if result.exists():
        return
    clock=time.monotonic()
    db=folder/"operations.sqlite"
    start_path=folder/"start.json"
    if arm!="llm_only" and not db.exists():
        temporary=db.with_suffix(".tmp")
        shutil.copyfile(source/"operations.sqlite",temporary)
        temporary.replace(db)
    if start_path.exists():
        first=json.loads(start_path.read_text())
        thread, start=first["thread"],first["start"]
    else:
        # Approval is issued only after start.json is synced. An interrupted start
        # can use a new thread without reapplying a previous transaction.
        thread=f"{source.name}-{arm}-{time.time_ns()}"
        start=blind(folder,thread,request) if arm=="llm_only" else run(folder,thread,mode=arm,intake=request)
        save(start_path,{"thread":thread,"start":start,"start_seconds":time.monotonic()-clock})
    final=None
    if start.get("proposal"):
        decision=HumanDecision(proposal_id=start["proposal"]["proposal_id"],
                               version=start["proposal"]["version"],approve=True)
        state=current_state(folder,thread)
        if state and not state.interrupts and not state.next:
            final=state.values
        else:
            # Explicit benchmark operator on an isolated fixture copy. No label
            # participates in this decision, which still enters the approval gate.
            save(folder/"operator.json",decision.model_dump())
            final=run(folder,thread,mode=arm,decision=decision)
    save(result,{"architecture":arm,"case":source.name,"start":start,"final":final,
                 "audit":audit(folder,start),"start_seconds":json.loads(start_path.read_text())["start_seconds"],
                 "worker_seconds":time.monotonic()-clock})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    request=EvaluationIntake.model_validate_json((args.source/"request.json").read_text())
    for arm in ARMS:
        run_arm(args.source,args.output,arm,request)


if __name__=="__main__":
    main()
