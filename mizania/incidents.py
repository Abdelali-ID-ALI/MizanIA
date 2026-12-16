"""Deterministic event-first consolidation and agent-facing evidence contract."""
import json
from collections import defaultdict
from dataclasses import asdict

from .data import connect
from .detect import stable


def fault_signature(alert):
    evidence = alert.evidence
    if alert.rule == "unit" and evidence.get("mediated") is not None and evidence.get("units") is not None:
        return "up" if evidence["mediated"] > evidence["units"] else "down"
    if alert.rule in {"missing", "late", "duplicate"}:
        return alert.rule
    amount = alert.suspect_cents or 0
    return "up" if amount > 0 else "down" if amount < 0 else "unchanged"


def consolidate(alerts, method, *, legacy=False):
    buckets = defaultdict(list)
    aggregate = defaultdict(list)
    for a in sorted({a.id:a for a in alerts}.values(), key=lambda a:(a.day,a.id)):
        if a.event_id is None:
            aggregate[a.day,a.plan_id].append(a)
        else:
            direction = ((a.suspect_cents or 0)>0)-((a.suspect_cents or 0)<0)
            signature = direction if legacy else fault_signature(a)
            buckets[a.plan_id,a.stage,a.rule,signature].append(a)

    groups, covered = [], set()
    for key in sorted(buckets):
        cluster = []
        for a in buckets[key]:
            if cluster and a.day > cluster[-1].day + 1:
                groups.append(cluster)
                cluster = []
            cluster.append(a)
        groups.append(cluster)
    for group in groups:
        covered.update((a.day,a.plan_id) for a in group)
        group.extend(a for k in sorted({(a.day,a.plan_id) for a in group} & aggregate.keys()) for a in aggregate[k])
    groups.extend(group for k,group in sorted(aggregate.items()) if k not in covered)

    incidents, charged = [], set()
    for group in groups:
        individual = sorted((a for a in group if a.event_id is not None),key=lambda a:a.id)
        anchors = individual or group
        ids = sorted(a.id for a in group)
        event_ids = sorted({a.event_id for a in individual})
        financial = {}
        for a in individual:
            if a.event_id not in charged and a.suspect_cents is not None:
                financial[a.event_id] = a.suspect_cents
                charged.add(a.event_id)
        gross = sum(abs(cents) for cents in financial.values())
        corroboration = int(bool(individual) and len(individual)<len(group))
        severity = max(a.severity for a in group)
        incidents.append({
            "contract_version":1,"id":stable(method,*sorted(a.id for a in anchors)),
            "method":method,"status":"open","plan_id":anchors[0].plan_id,
            "start_day":min(a.day for a in anchors),"end_day":max(a.day for a in anchors),
            "priority":min(100,12*severity+min(20,2*len(event_ids))+min(20,gross//25)+8*corroboration),
            "events":event_ids,"scopes":sorted({(a.day,a.plan_id) for a in anchors}),
            "symptoms":sorted({a.rule for a in anchors}),"stages":sorted({a.stage for a in anchors}),
            "alert_ids":ids,"associated_cents":sum(financial.values()) if financial else None,
            "financial_event_ids":sorted(financial),
            "evidence":[asdict(a) | {"id":a.id} for a in sorted(group,key=lambda a:a.id)]
        })
    return sorted(incidents,key=lambda i:(-i["priority"],i["id"]))


def persist(path, alerts, incidents):
    with connect(path,True) as db:
        db.executemany("INSERT OR IGNORE INTO alerts VALUES (?,?,?,?,?,?,?,?,?,?,?)", [
            (a.id,a.detector,a.rule,a.day,a.detected_day,a.plan_id,a.stage,a.event_id,a.severity,
             a.suspect_cents,json.dumps(a.evidence)) for a in alerts])
        for i in incidents:
            db.execute("""INSERT INTO incidents VALUES (?,?,?,?) ON CONFLICT(id)
                       DO UPDATE SET priority=excluded.priority, contract=excluded.contract""",
                       (i["id"],i["method"],i["priority"],json.dumps(i)))
            db.executemany("INSERT OR IGNORE INTO incident_alerts VALUES (?,?)",
                           [(i["id"],a) for a in i["alert_ids"]])
            db.execute("INSERT OR IGNORE INTO audit_records VALUES (?,?,?)",
                       (stable(i["id"],"opened"),i["id"],"opened"))
