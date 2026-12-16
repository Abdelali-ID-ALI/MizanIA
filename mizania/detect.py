"""Operational-only snapshots and first-level deterministic alerts."""
import hashlib
import json
from dataclasses import dataclass
from collections import defaultdict

from .data import connect, reference


def stable(*values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:24]


@dataclass(frozen=True)
class Alert:
    detector: str
    rule: str
    stage: str
    day: int
    detected_day: int
    plan_id: int
    event_id: int | None
    severity: int
    suspect_cents: int | None
    evidence: dict

    @property
    def id(self):
        return stable(self.detector,self.rule,self.day,self.plan_id,self.event_id)


def observations(path, cfg, end):
    with connect(path) as db:
        pipeline = {r["event_id"]:dict(r) for r in db.execute("""
            SELECT m.event_id,m.quantity AS mediated,r.tariff_id AS applied_tariff,r.quota_used,r.cents AS rated_cents
            FROM mediated m LEFT JOIN rated r USING(event_id)""")}
        posted = defaultdict(list)
        for row in db.execute("SELECT event_id,billed_day,cents FROM billing ORDER BY billed_day,id"):
            posted[row["event_id"]].append((row["billed_day"],row["cents"]))
        queued = {r[0] for r in db.execute("""SELECT l.event_id FROM pipeline_logs l JOIN raw_usage u ON u.id=l.event_id
                    WHERE l.stage='billing' AND l.status='queued' AND l.day<=u.day+?""",(cfg.grace_days,))}
        rejected = {r[0] for r in db.execute("SELECT event_id FROM pipeline_logs WHERE stage='mediation' AND status='rejected'")}
        for row in reference(db,end):
            event, day = row["id"], row["day"]
            grace = day + cfg.grace_days
            past = [b for b in posted[event] if b[0] <= grace]
            first = posted[event][0][0] if posted[event] else None
            yield row | pipeline.get(event,{}) | {
                "bills":len(past), "billed":sum(b[1] for b in past),
                "first_bill_at_review":first if first is not None and first <= day+cfg.loss_days else None,
                "lag":past[0][0]-day if past else cfg.grace_days,
                "queued":event in queued,"rejected":event in rejected}


def rule_alerts(records, cfg, as_of):
    alerts = []
    for r in records:
        day = r["day"]
        if day < cfg.test_start or day + cfg.grace_days > as_of or r["expected"] is None:
            continue
        expected = r["expected"]
        impact = r["billed"]-expected
        signals = []
        if r.get("mediated") != r["units"]:
            signals.append(("unit","mediation",3))
        elif r.get("applied_tariff") is not None:
            if r["applied_tariff"] != r["tariff_id"] or (r["quota_used"] == r["quota"] and r["rated_cents"] != expected):
                signals.append(("tariff","rating",3))
            if r["quota_used"] != r["quota"]:
                signals.append(("quota","rating",2))
        if r["bills"] > 1:
            signals.append(("duplicate","billing",3))
        if r["bills"] == 0:
            if r["queued"] or (r["first_bill_at_review"] is not None and r["first_bill_at_review"] <= as_of):
                signals.append(("late","billing",2))
            elif day + cfg.loss_days <= as_of:
                signals.append(("missing","billing",4))
        for rule,stage,severity in signals:
            detected = day+(cfg.loss_days if rule=="missing" else cfg.grace_days)
            alerts.append(Alert("rules",rule,stage,day,detected,r["plan_id"],r["id"],severity,impact,
                                {k:r.get(k) for k in ("units","mediated","tariff_id","applied_tariff","quota",
                                                      "quota_used","expected","rated_cents","billed","bills","queued")}))
    return alerts
