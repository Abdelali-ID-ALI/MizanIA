"""Exercise strict multi-agent investigation and durable approval on a fixture copy."""
import argparse
import json
import shutil
import time
from pathlib import Path

from mizania.agents import domain, transactions
from mizania.agents.contracts import EvaluationIntake, HumanDecision
from mizania.agents.provider import ProviderSettings
from mizania.agents.run import run
from mizania.data import connect

from .worker import audit, current_state, save


def observed(path,scope):
    with connect(path) as db:
        cfg,rows=domain.get_rows(db,scope)
        snapshots=[domain.snapshot(db,row) for row in rows]
    return {str(s["raw"]["id"]):{"families":sorted(domain.classify(s,cfg,scope.as_of)),
             "billing":s["bills"],"rated":s["rated"],"mediated":s["mediated"]} for s in snapshots}


def investigate(source,target,request,settings=None):
    path=target/"operations.sqlite"
    if path.exists():
        raise ValueError("Use a new output directory to retain the incomplete investigation")
    shutil.copyfile(source/"operations.sqlite",path)
    before=observed(path,request.scope)
    thread=f"strict-{source.name}-{time.time_ns()}"
    clock=time.monotonic()
    start=run(target,thread,intake=request,llm_settings=settings)
    save(target/"start.json",{"thread":thread,"before":before,"start":start,
                               "start_seconds":time.monotonic()-clock})


def finish(source,target,request):
    record=json.loads((target/"start.json").read_text())
    start=record["start"]
    path=target/"operations.sqlite"
    final=None
    proposal=start.get("proposal")
    after_investigation=observed(path,request.scope)
    decision_path=target/"operator.json"
    if not decision_path.exists() and after_investigation!=record["before"]:
        raise RuntimeError("Investigation changed financial records before approval")
    if proposal:
        state=current_state(target,record["thread"])
        if not decision_path.exists():
            if not state.interrupts or not start["strategy"]["verified"]:
                raise RuntimeError("Verified proposal did not wait for approval")
            claims=start["diagnosis"]["claims"]
            if claims!={event:row["families"] for event,row in record["before"].items()}:
                raise RuntimeError("Operator controls contradict the diagnosis")
            try:
                transactions.apply(path,proposal["proposal_id"])
            except domain.Unsafe as exc:
                if "Approval is required" not in str(exc):
                    raise
            else:
                raise RuntimeError("Unapproved transaction was allowed")
            save(decision_path,{"proposal_id":proposal["proposal_id"],"version":proposal["version"],"approve":True})
        decision=HumanDecision.model_validate_json(decision_path.read_text())
        if state.interrupts or state.next:
            final=run(target,record["thread"],decision=decision)
        else:
            final={"status":state.values["status"],"recovered_from_checkpoint":True}
        if final["status"]!="applied":
            raise RuntimeError(f"Unexpected approval result: {final['status']}")
    after=observed(path,request.scope)
    if proposal and any(set(row["families"])-{"late"} for row in after.values()):
        raise RuntimeError("Post-approval business controls failed")
    save(target/"result.json",{"case":source.name,**record,"after":after,"final":final,
                               "audit":audit(target,start),"approval_gate_checked":proposal is not None})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("target",type=Path)
    parser.add_argument("--finish",action="store_true")
    parser.add_argument("--llm-config",type=Path)
    args=parser.parse_args()
    request=EvaluationIntake.model_validate_json((args.source/"request.json").read_text())
    if args.finish:
        finish(args.source,args.target,request)
    else:
        settings=ProviderSettings.model_validate_json(args.llm_config.read_text()) if args.llm_config else None
        investigate(args.source,args.target,request,settings)


if __name__=="__main__":
    main()
