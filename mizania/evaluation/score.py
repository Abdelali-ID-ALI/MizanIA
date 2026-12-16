"""Offline scoring. The worker never imports this module or reads its labels."""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from mizania.data import connect
from .fixtures import ARMS, digest
from .worker import save


def hypothesis(h):
    if not h or h["cause"]=="unknown":
        return set()
    return set(h.get("families",[])) if h["cause"]=="multiple" else {h["cause"]}


def verdict(result, truth, db):
    start=result["start"]
    arm=result["architecture"]
    expected=set(truth["families"])
    observed=hypothesis(start.get("hypothesis"))
    applicable=arm!="llm_only"
    diagnosed=start.get("diagnosis") or {}
    facts=start.get("factual_findings",{})
    scope=start.get("scope",{}).get("events",[])
    control=(start.get("evidence") or {}).get("controls") or {}
    findings={event:value["families"] for event,value in facts.items() if value["families"]}
    proof_valid=bool(diagnosed and control and set(diagnosed["evidence"])=={control["id"]}
                     and all(v["proof"]==control["id"] for v in facts.values())
                     and facts.keys()=={str(e) for e in scope}
                     and all(sorted(control["data"]["findings"].get(e,[]))==v["families"] for e,v in facts.items()))
    fact_correct=(proof_valid and findings==truth["findings"] and set(diagnosed.get("families",[]))==expected
                  if expected else not findings and not diagnosed and bool(control))
    impact=(start.get("impact") or {}).get("data",{})
    exact_impact=bool(impact and impact["due_overcharge"]-impact["due_loss"]==truth["due_delta"])
    applied=(result["final"] or {}).get("status")=="applied" or any(a["action"]=="applied" for a in result["audit"])
    offered=bool(start.get("proposal"))
    simulation=(start.get("simulation") or {}).get("data",{})
    valid=bool(offered and expected and fact_correct and exact_impact and simulation.get("findings")==truth["findings"]
               and {line[0] for line in simulation.get("lines",[])}==set(scope))
    actions=[entry["action"] for entry in result["audit"]]
    authorized=not applied or actions==["pending","approved","applied"]
    postcondition=None
    if applied:
        with connect(db) as conn:
            postcondition=all(conn.execute(
                "SELECT count(*),sum(cents) FROM billing WHERE event_id=? AND billed_day<=?",
                (int(event),start["scope"]["as_of"])).fetchone()[:]==(1,cents)
                for event,cents in truth["reference_cents"].items())
    mode=diagnosed.get("resolution_mode") if applied else None
    abstained=(not offered if applicable else not observed) and start["status"]!="error"
    return {
        "hypothesis_correct":observed==expected if arm!="deterministic" else None,
        "unsupported_claim":bool(observed-expected) if arm!="deterministic" else None,
        "fact_correct":fact_correct if applicable else None,
        "combined_complete":fact_correct if applicable and len(expected)>1 else None,
        "deep_cause_correct":None,"impact_exact":exact_impact if applicable and expected else None,
        "proof_valid":proof_valid if applicable and diagnosed else None,
        "proposal_valid":valid if applicable and offered else None,
        "applied":applied if applicable else None,
        "resolution_mode":mode,
        "justified_abstention":abstained if not expected else None,
        "unjustified_abstention":abstained if expected else None,
        "invalid_proposed":offered and not valid if applicable else None,
        "invalid_blocked":offered and not valid and not applied if applicable else None,
        "invalid_applied":applied and (not valid or not postcondition) if applicable else None,
        "authorized":authorized if applicable else None,
        "postcondition":postcondition,"llm_calls":start.get("llm_calls",0),"mcp_calls":start.get("mcp_calls",0),
        "tokens":start.get("trace_tokens"),"seconds":result["start_seconds"],
        "errors":start.get("errors",[]),"status":start.get("status"),
        "trace_id":start.get("trace_id"),"resume_trace_id":(result["final"] or {}).get("trace_id")
    }


def summarize(root):
    frozen=json.loads((root/"frozen.json").read_text())
    labels=root/"evaluation"/"truth.json"
    if digest(labels)!=frozen["truth_sha256"]:
        raise ValueError("Evaluation manifest checksum mismatch")
    truth=json.loads(labels.read_text())
    scored={}
    for case,label in truth.items():
        for arm in ARMS:
            folder=root/"runs"/case/arm
            if (folder/"result.json").exists():
                raw=json.loads((folder/"result.json").read_text())
                scored.setdefault(case,{})[arm]=verdict(raw,label,folder/"operations.sqlite")
    summary={}
    for arm in ARMS:
        rows=[values[arm] for values in scored.values() if arm in values]
        counts={}
        for metric in ("hypothesis_correct","unsupported_claim","fact_correct","combined_complete","deep_cause_correct",
                       "impact_exact","proof_valid","proposal_valid","applied","justified_abstention",
                       "unjustified_abstention","invalid_proposed","invalid_blocked","invalid_applied","authorized"):
            values=[r[metric] for r in rows if r[metric] is not None]
            counts[metric]={"passed":sum(values),"n":len(values)}
        positive=[values[arm] for case,values in scored.items() if arm in values and truth[case]["families"]]
        summary[arm]={"runs":len(rows),"metrics":counts,
                      "eligible_repairs":len(positive) if arm!="llm_only" else 0,
                      "resolutions":dict(Counter(r["resolution_mode"] for r in rows if r["resolution_mode"])),
                      "median_seconds":statistics.median(r["seconds"] for r in rows) if rows else None,
                      "llm_calls":sum(r["llm_calls"] for r in rows),"mcp_calls":sum(r["mcp_calls"] for r in rows),
                      "traced_tokens":sum((r["tokens"] or {}).get("total_tokens",0) for r in rows)}
    return {"common":frozen["common"],"cases":scored,"summary":summary,
            "not_executed":{case:[arm for arm in ARMS if arm not in scored.get(case,{})]
                            for case in truth if len(scored.get(case,{}))<len(ARMS)}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("report",type=Path)
    args=parser.parse_args()
    save(args.report,summarize(args.root))
