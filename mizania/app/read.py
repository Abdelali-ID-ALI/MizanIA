"""Read models of operational sources and preserved evaluation data."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from mizania.cli import load_config
from mizania.data import connect, reference

EVIDENCE = Path(__file__).resolve().parents[2]/"docs/evidence"


def audit(path):
    with connect(path) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        proposals = [] if "correction_audit" not in tables else [
            dict(row) | {"detail":json.loads(row["detail"])} for row in db.execute(
                "SELECT rowid AS sequence,pid,action,detail FROM correction_audit ORDER BY rowid DESC LIMIT 200")]
        events = [] if "audit_records" not in tables else [dict(row) for row in db.execute(
            "SELECT * FROM audit_records ORDER BY rowid DESC LIMIT 200")]
    return {"corrections":proposals,"incidents":events}


def incidents(path):
    with connect(path) as db:
        items = [json.loads(row[0]) for row in db.execute(
            "SELECT contract FROM incidents WHERE method IN ('rules','shadow') ORDER BY priority DESC,id")]
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='correction_proposals'").fetchone():
            covered = set()
            for row in db.execute("SELECT scope FROM correction_proposals WHERE status='applied'"):
                covered.update(json.loads(row[0])["events"])
            for item in items:
                if item["events"] and set(item["events"]) <= covered:
                    item["status"] = "corrected"
    return items


def kpis(path):
    config = load_config(path)
    clock = config.days-1+config.loss_days
    with connect(path) as db:
        current = defaultdict(list)
        for row in db.execute("SELECT event_id,billed_day,cents FROM billing WHERE billed_day<=?", (clock,)):
            current[row["event_id"]].append((row["billed_day"],row["cents"]))
        original = {}
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='correction_proposals'").fetchone():
            for row in db.execute("""SELECT p.before_state FROM correction_audit a
                JOIN correction_proposals p ON a.pid=p.id WHERE a.action='applied' ORDER BY a.rowid"""):
                for state in json.loads(row[0]):
                    event = state["raw"]["id"]
                    original.setdefault(event,[(b["billed_day"],b["cents"]) for b in state["bills"]])
        days = defaultdict(Counter)
        unrated = 0
        for row in reference(db, config.days):
            if row["expected"] is None:
                unrated += 1
                continue
            event, day, expected = row["id"], row["day"], row["expected"]
            due = sum(cents for when,cents in original.get(event,current[event]) if when<=day+config.grace_days)
            live = sum(cents for _,cents in current[event])
            days[day].update(expected_cents=expected,billed_cents=live,historical_due_billed_cents=due,
                             historical_loss_cents=max(expected-due,0),historical_overcharge_cents=max(due-expected,0),
                             outstanding_loss_cents=max(expected-live,0),outstanding_overcharge_cents=max(live-expected,0))
    rows = incidents(path)
    totals = Counter()
    for entry in days.values():
        totals.update(entry)
    return {"totals":dict(totals),"days":[{"day":key,**days[key]} for key in sorted(days)],
            "unrated_events":unrated,"clock":clock,
            "incidents":dict(Counter(row["method"] for row in rows)),
            "families":dict(Counter(f for row in rows if row["method"]=="rules" for f in row["symptoms"]))}
