"""Prepare immutable inputs and a separate evaluator-only manifest."""
import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from gate0.llm import MODEL
from mizania.agents.contracts import Budget
from mizania.data import Config, connect, reference, seed_database
from mizania.detect import observations, rule_alerts, stable
from mizania.inject import mutate

ARMS = ("llm_only", "single", "multi", "deterministic")
FROZEN_CODE = (
    "mizania/agents/graph.py", "mizania/agents/contracts.py", "mizania/agents/domain.py",
    "mizania/agents/transactions.py", "mizania/agents/mcp.py", "mizania/agents/run.py",
    "mizania/data.py", "mizania/evaluation/worker.py", "mizania/evaluation/score.py",
    "gate0/llm.py",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(root, config_path):
    config = json.loads(config_path.read_text())
    cfg = Config(**config["simulation"])
    budget = Budget.model_validate(config["budget"]).model_dump()
    root.mkdir(parents=True)
    cases = root / "inputs"
    cases.mkdir()
    evaluator = root / "evaluation"
    evaluator.mkdir(mode=0o700)
    clean = root / "source.sqlite"
    seed_database(clean, cfg)
    with connect(clean) as db:
        candidates = [r for r in reference(db, cfg.days)
                      if r["day"] >= cfg.test_start and r["expected"] is not None]
    buckets = defaultdict(list)
    for row in candidates:
        buckets[row["day"], row["plan_id"]].append(row)
    rng = np.random.default_rng(cfg.seed + 1)
    order = rng.permutation(len(buckets))
    groups = [list(buckets.values())[index] for index in order]
    for group in groups:
        rng.shuffle(group)
    manifest = {}
    used = set()
    frozen = {"model":MODEL, "threads":2,"context":4096,"temperature":0,"seed":7,
              "budget":budget,"arms":list(ARMS),"common":[],"cases":{},
              "config":config,"code":{name:digest(Path(name)) for name in FROZEN_CODE}}
    for i,(kind,families,intensity) in enumerate(config["scenarios"],1):
        name = f"case-{i:02d}"
        rows = []
        for group in groups:
            rows = []
            for family in families or [None]:
                row = next((r for r in group if r["id"] not in used
                            and all(r["id"]!=x["id"] for x in rows)
                            and (family not in ("tariff","duplicate") or r["expected"]>0)
                            and (family!="quota" or r["quota"]>0)
                            and (family!="unit" or r["units"]>1)),None)
                if row is None:
                    break
                rows.append(row)
            if len(rows)==max(1,len(families)):
                break
        else:
            raise ValueError(f"Cannot sample {name}")
        events = sorted(r["id"] for r in rows)
        used.update(events)
        path = cases/name
        path.mkdir()
        db_path = path/"operations.sqlite"
        shutil.copyfile(clean,db_path)
        as_of = rows[0]["day"] + (cfg.loss_days if "missing" in families else cfg.grace_days)
        due = None
        with connect(db_path,True) as db:
            for row,family in zip(rows,families):
                mutate(db,row,family,cfg.grace_days,intensity)
            if kind=="insufficient":
                event = events[0]
                db.execute("DELETE FROM billing WHERE event_id=?",(event,))
                db.execute("DELETE FROM rated WHERE event_id=?",(event,))
            if kind=="fault":
                due = sum(db.execute("SELECT COALESCE(sum(cents),0) FROM billing WHERE event_id=? AND billed_day<=?",
                                     (r["id"],r["day"]+cfg.grace_days)).fetchone()[0]-r["expected"] for r in rows)
        operational = rule_alerts((r for r in observations(db_path,cfg,cfg.days) if r["id"] in events),cfg,as_of)
        triggers = {str(event):sorted({a.rule for a in operational if a.event_id==event}) for event in events}
        if kind=="contradictory":
            triggers[str(events[0])]=["duplicate"]
        request = {"scope":{"incident_id":stable(name,events),"events":events,"as_of":as_of},
                   "triggers":triggers,"symptoms":sorted({v for values in triggers.values() for v in values}),
                   "budget":budget}
        request_path=path/"request.json"
        request_path.write_text(json.dumps(request,indent=2)+"\n")
        frozen["cases"][name]={"db":digest(db_path),"request":digest(request_path)}
        if i<=config["common_count"]:
            frozen["common"].append(name)
        manifest[name]={"kind":kind,"families":sorted(families),"due_delta":due,
                        "findings":{str(r["id"]):[family] for r,family in zip(rows,families)},
                        "reference_cents":{str(r["id"]):r["expected"] for r in rows},
                        "intensity":intensity,"deep_cause":None}
    (evaluator/"truth.json").write_text(json.dumps(manifest,indent=2)+"\n")
    frozen["truth_sha256"]=digest(evaluator/"truth.json")
    (root/"frozen.json").write_text(json.dumps(frozen,indent=2)+"\n")
    return frozen


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--config",type=Path,default=Path("configs/phase3.json"))
    args=parser.parse_args()
    frozen=prepare(args.root,args.config)
    print(f"Frozen {len(frozen['cases'])} cases and {len(frozen['common'])} common cases")
