"""Phase 1 entry points. Generation and evaluation are the only truth-aware commands."""
import argparse
import json
import resource
import time
from collections import Counter
from pathlib import Path

from .data import Config, connect, seed_database
from .detect import observations, rule_alerts
from .incidents import consolidate, persist
from .inject import inject
from .models import features, score_test, train

METHODS = ("rules","mad","iforest","hybrid")


def write(path, data):
    path.write_text(json.dumps(data,indent=2)+"\n")


def load_config(db_path):
    with connect(db_path) as db:
        return Config(**json.loads(db.execute("SELECT value FROM configuration WHERE key='simulation'").fetchone()[0]))


def generate(root, cfg):
    root.mkdir(parents=True,exist_ok=True)
    db, truth = root/"operations.sqlite", root/"evaluation"/"truth.json"
    if db.exists() or truth.exists():
        raise FileExistsError("Select a new output directory for generation")
    truth.parent.mkdir(mode=0o700,exist_ok=True)
    seed_database(db,cfg)
    inject(db,truth,cfg)


def detect(db, model):
    cfg = load_config(db)
    start = time.perf_counter()
    rows = list(observations(db,cfg,cfg.days))
    frame = features(rows)
    preparation = time.perf_counter()-start
    elapsed, alerts, scores = {}, {}, {}
    start = time.perf_counter()
    alerts["rules"] = rule_alerts(rows,cfg,cfg.days-1+cfg.loss_days)
    elapsed["rules"] = time.perf_counter()-start
    for name in ("mad","iforest"):
        start = time.perf_counter()
        alerts[name],scores[name] = score_test(frame,model,cfg.grace_days,name)
        elapsed[name] = time.perf_counter()-start
    alerts["hybrid"] = alerts["rules"]+alerts["iforest"]
    elapsed["hybrid"] = elapsed["rules"]+elapsed["iforest"]
    incidents = {}
    for method in METHODS:
        start = time.perf_counter()
        incidents[method] = consolidate(alerts[method],method)
        elapsed[method] += time.perf_counter()-start
    return alerts,incidents,scores,elapsed,preparation


def metrics(tp,fp,fn):
    return {"tp":tp,"fp":fp,"fn":fn,"precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),
            "f1":2*tp/max(1,2*tp+fp+fn)}


def set_metrics(actual, expected):
    return metrics(len(actual & expected),len(actual-expected),len(expected-actual))


def match(incidents,truth):
    # Maximum-cardinality one-to-one matching. Prefer more specific evidence on ties.
    links = {}
    for i in incidents:
        if i["events"]:
            events = set(i["events"])
            candidates = [(len(events & t["events"]),t["id"]) for t in truth if t["family"] in i["symptoms"]]
        else:
            scopes = {tuple(k) for k in i["scopes"]}
            candidates = [(len(scopes & t["scopes"]),t["id"]) for t in truth]
        links[i["id"]] = [tid for overlap,tid in sorted(candidates,key=lambda k:(-k[0],k[1])) if overlap]
    matched = {}
    def place(i, seen):
        for t in links[i]:
            if t in seen:
                continue
            seen.add(t)
            if t not in matched or place(matched[t],seen):
                matched[t] = i
                return True
        return False
    for incident in sorted(incidents,key=lambda i:(not i["events"],i["id"])):
        place(incident["id"],set())
    return matched


def evaluate(alerts, incidents, truth):
    for t in truth:
        t["events"] = {r["event"] for r in t["affected"]}
        t["scopes"] = {(d,t["plan_id"]) for d in t["days"]}
    event_labels = {(e,t["family"]) for t in truth for e in t["events"]}
    bucket_labels = set().union(*(t["scopes"] for t in truth))
    out, detected = {}, {}
    for name in METHODS:
        inc = incidents[name]
        matches = match(inc,truth)
        detected[name] = set(matches)
        events = {(a.event_id,a.rule) for a in alerts[name] if a.event_id is not None}
        buckets = {(a.day,a.plan_id) for a in alerts[name]}
        out[name] = {
            "individual":set_metrics(events,event_labels) if name in ("rules","hybrid") else None,
            "aggregate":set_metrics(buckets,bucket_labels),
            "incidents":metrics(len(matches),len(inc)-len(matches),len(truth)-len(matches)),
            "matched":matches,"alert_count":len(alerts[name]),"incident_count":len(inc),
            "linked_aggregate_alerts":len({a["id"] for i in inc if i["events"] for a in i["evidence"] if a["event_id"] is None}),
            "unique_financial_events":sum(len(i["financial_event_ids"]) for i in inc),
            "signed_cents":sum(i["associated_cents"] or 0 for i in inc)
        }
    rule_detected = detected["rules"]
    hybrid_only = detected["hybrid"]-rule_detected
    return out, {
        "iforest_incidents_beyond_rules":sorted(detected["iforest"]-rule_detected),
        "hybrid_incidents_beyond_rules":sorted(hybrid_only),
        "hybrid_additional_fp":out["hybrid"]["incidents"]["fp"]-out["rules"]["incidents"]["fp"],
        "exclusive":{name:sorted(ids-set().union(*(v for k,v in detected.items() if k!=name)))
                     for name,ids in detected.items()},
        "exclusive_standalone":{name:sorted(detected[name]-set().union(*(detected[k] for k in METHODS[:3] if k!=name)))
                                for name in METHODS[:3]}
    }


def benchmark(root, *, model=None):
    db,model = root/"operations.sqlite",model or root/"model"
    alerts,incidents,scores,elapsed,preparation = detect(db,model)
    # Evaluation labels enter only after detectors and consolidation finish.
    truth = json.loads((root/"evaluation"/"truth.json").read_text())
    comparisons,added = evaluate(alerts,incidents,truth)
    with connect(db) as conn:
        volumes = {table:conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                   for table in ("subscribers","plans","subscriptions","tariffs","raw_usage",
                                 "mediated","rated","billing","pipeline_logs")}
        assert conn.execute("PRAGMA foreign_key_check").fetchone() is None
    persist(db,[a for name in METHODS[:3] for a in alerts[name]],
            [i for name in METHODS for i in incidents[name]])
    write(root/"scores.json",scores)
    report = {"volumes":volumes,"families":dict(Counter(t["family"] for t in truth)),
              "affected_events":sum(len(t["events"]) for t in truth),
              "truth_by_id":{t["id"]:t["family"] for t in truth},
              "model":json.loads((model/"model.json").read_text()),"comparisons":comparisons,
              "added_value":added,"seconds":{"shared_preparation":preparation,**elapsed},
              "peak_process_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    write(root/"benchmark.json",report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["generate","train","detect","benchmark","all"])
    parser.add_argument("directory",type=Path)
    parser.add_argument("--config",type=Path,default=Path("configs/phase1-nominal.json"))
    args = parser.parse_args()
    root,command = args.directory,args.command
    db,model = root/"operations.sqlite",root/"model"
    if command in ("generate","all"):
        generate(root,Config(**json.loads(args.config.read_text())))
    if command in ("train","all"):
        cfg = load_config(db)
        frame = features(observations(db,cfg,cfg.days))
        train(frame,cfg,model)
    if command == "detect":
        alerts,incidents,scores,_,_ = detect(db,model)
        persist(db,[a for name in METHODS[:3] for a in alerts[name]],
                [i for name in METHODS for i in incidents[name]])
        write(root/"scores.json",scores)
    if command in ("benchmark","all"):
        print(json.dumps(benchmark(root),indent=2))


if __name__ == "__main__":
    main()
