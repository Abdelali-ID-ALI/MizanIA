"""Scenario authoring. Only the evaluation runner reads the separate truth file."""
import json
from pathlib import Path

import numpy as np

from .data import charge, connect, log, reference

FAMILIES = ("missing", "duplicate", "tariff", "quota", "unit", "late")
STAGES = {"missing":"billing","duplicate":"billing","tariff":"rating",
          "quota":"rating","unit":"mediation","late":"billing"}
CAUSES = {"missing":"bill posting dropped", "duplicate":"posting replay",
          "tariff":"wrong tariff selected", "quota":"entitlement omitted",
          "unit":"source unit scaled incorrectly", "late":"posting backlog"}


def snapshot(db, event):
    return dict(db.execute("""SELECT m.quantity AS units,r.tariff_id,r.quota_used,r.cents AS rated_cents,
        (SELECT SUM(cents) FROM billing WHERE event_id=?) AS billed_cents,
        (SELECT COUNT(*) FROM billing WHERE event_id=?) AS bill_count,
        (SELECT MIN(billed_day) FROM billing WHERE event_id=?) AS first_bill_day
        FROM mediated m JOIN rated r USING(event_id) WHERE event_id=?""", (event,event,event,event)).fetchone())


def mutate(db, row, family, grace, intensity):
    event, day = row["id"], row["day"]
    if family == "missing":
        db.execute("DELETE FROM billing WHERE event_id=?", (event,))
        db.execute("DELETE FROM pipeline_logs WHERE event_id=? AND stage='billing'", (event,))
    elif family == "duplicate":
        db.execute("INSERT INTO billing(event_id,billed_day,cents) VALUES (?,?,?)",
                   (event,day,row["expected"]))
        log(db,event,day,"billing","posted")
    elif family == "late":
        lag = grace + 1 + intensity
        db.execute("UPDATE billing SET billed_day=? WHERE event_id=?", (day+lag,event))
        db.execute("DELETE FROM pipeline_logs WHERE event_id=? AND stage='billing'", (event,))
        log(db,event,day,"billing","queued")
        log(db,event,day+lag,"billing","posted")
    else:
        units, tariff, quota, cents = row["units"], row["tariff_id"], row["quota"], row["expected"]
        if family == "tariff":
            candidate = db.execute("SELECT id,cents FROM tariffs WHERE kind=? AND id<>? AND cents<>? ORDER BY ABS(cents-?),id LIMIT 1",
                                   (row["kind"],tariff,row["rate"],row["rate"])).fetchone()
            tariff, rate = (candidate["id"], candidate["cents"]) if candidate else (tariff, row["rate"]+intensity)
            quota, cents = charge(units, quota, row["block"], rate)
        elif family == "quota":
            quota, cents = charge(units, max(0,quota-intensity*row["block"]), row["block"], row["rate"])
        else:
            units = max(1, units//(1+intensity)) if row["kind"] != "sms" else units+intensity
            db.execute("UPDATE mediated SET quantity=? WHERE event_id=?", (units,event))
            quota, cents = charge(units, quota, row["block"], row["rate"])
        db.execute("UPDATE rated SET tariff_id=?,quota_used=?,cents=? WHERE event_id=?",
                   (tariff,quota,cents,event))
        db.execute("UPDATE billing SET cents=? WHERE event_id=?", (cents,event))


def inject(db_path, truth_path, cfg):
    rng = np.random.default_rng(cfg.seed + 1)
    truth, used = [], set()
    with connect(db_path, True) as db:
        rows = [r for r in reference(db,cfg.days) if r["day"] >= cfg.test_start and r["units"] is not None]
        # Paired families occupy a shared day and plan, on distinct events. Later waves span days.
        for wave, (offset, width, counts) in enumerate([(1,1,[1]),(5,1,[5]),(9,2,[2,7]),(13,3,[1,4,9])]):
            offset = min(offset, cfg.days-cfg.test_start-width)
            for index, family in enumerate(FAMILIES):
                groups = {}
                for r in rows:
                    if r["id"] in used or not offset <= r["day"]-cfg.test_start < offset+width:
                        continue
                    if family == "quota" and not r["quota"] or family in ("duplicate","tariff") and not r["expected"]:
                        continue
                    groups.setdefault(r["plan_id"], {}).setdefault(r["day"], []).append(r)
                order = sorted(groups)
                rng.shuffle(order)
                if wave == 1 and truth and index % 2:
                    preferred = truth[-1]["plan_id"]
                    order.sort(key=lambda plan: plan != preferred)
                eligible = [p for p in order if len(groups[p]) == width]
                if not eligible:
                    raise ValueError(f"Insufficient eligible records for {family} wave {wave + 1}")
                plan = eligible[0]
                affected = []
                for intensity, (day, candidates) in enumerate(sorted(groups[plan].items()),1):
                    for i in rng.choice(len(candidates), min(len(candidates), counts[intensity-1]), replace=False):
                        row = candidates[int(i)]
                        event = row["id"]
                        before = snapshot(db,event)
                        mutate(db,row,family,cfg.grace_days,intensity)
                        after = snapshot(db,event)
                        asof = db.execute("SELECT COALESCE(SUM(cents),0) FROM billing WHERE event_id=? AND billed_day<=?",
                                          (event,day+cfg.grace_days)).fetchone()[0]
                        affected.append({"event":event,"day":day,"before":before,"after":after,
                                         "delta_cents":asof-row["expected"]})
                        used.add(event)
                truth.append({"id":f"T{len(truth)+1:03}","family":family,"stage":STAGES[family],
                              "cause":CAUSES[family],"plan_id":plan,"wave":wave+1,
                              "days":sorted({a["day"] for a in affected}),"affected":affected,
                              "delta_cents":sum(a["delta_cents"] for a in affected)})
    Path(truth_path).write_text(json.dumps(truth, indent=2)+"\n")
