"""Scoped telecommunication evidence and deterministic corrective operations."""
import json
import sqlite3
from contextlib import closing

from mizania.data import Config, connect, reference
from mizania.detect import stable
from .contracts import Proof, Scope


class Unsafe(ValueError):
    pass


def investigation_scope(db, ids, as_of=None):
    query = "SELECT contract FROM incidents WHERE id=? AND method='rules'"
    contracts = [db.execute(query,(i,)).fetchone() for i in ids]
    if not ids or any(row is None for row in contracts):
        raise Unsafe("Only persisted rule incidents can trigger investigations")
    incidents = [json.loads(row[0]) for row in contracts]
    if len(incidents)>1:
        shared = set(map(tuple,incidents[0]["scopes"]))
        for incident in incidents[1:]:
            shared.intersection_update(map(tuple,incident["scopes"]))
        if not shared:
            raise Unsafe("A combined investigation requires a shared day and plan")
    events = sorted({e for i in incidents for e in i["events"]})
    if len(events)>24:
        raise Unsafe("Incident exceeds 24 events. No partial investigation was started")
    eligible = max(a["detected_day"] for i in incidents for a in i["evidence"] if a["event_id"] is not None)
    scope = Scope(incident_id=ids[0],events=events,as_of=eligible if as_of is None else as_of)
    if scope.as_of < eligible:
        raise Unsafe("Investigation clock precedes the triggering evidence")
    triggers={str(event):set() for event in events}
    for incident in incidents:
        for alert in incident["evidence"]:
            event=str(alert["event_id"])
            if event in triggers and alert["detector"]=="rules":
                triggers[event].add(alert["rule"])
    return scope,sorted({s for i in incidents for s in i["symptoms"]}),{
        event:sorted(families) for event,families in triggers.items()
    }


def operational_scope(db, ids, as_of=None):
    scope,symptoms,_=investigation_scope(db,ids,as_of)
    return scope,symptoms


def get_rows(db, scope):
    cfg = Config(**json.loads(db.execute("SELECT value FROM configuration WHERE key='simulation'").fetchone()[0]))
    wanted = set(scope.events)
    end = db.execute("SELECT MAX(day) FROM raw_usage WHERE id IN (%s)" %
                     ",".join("?" for _ in wanted),tuple(wanted)).fetchone()[0]
    if end is None:
        raise Unsafe("No source records for the incident")
    rows = [r for r in reference(db,min(scope.as_of,end)+1) if r["id"] in wanted]
    if len(rows)!=len(wanted):
        raise Unsafe("Source record is absent or outside the investigation clock")
    return cfg,rows


def snapshot(db,r):
    event = r["id"]
    def rows(query):
        return [dict(x) for x in db.execute(query,(event,))]
    return {
        "raw":{k:r[k] for k in ("id","day","kind","quantity","unit","subscription_id","units","quota","tariff_id","expected","rate","block")},
        "mediated":rows("SELECT quantity FROM mediated WHERE event_id=?"),
        "rated":rows("SELECT tariff_id,quota_used,cents FROM rated WHERE event_id=?"),
        "bills":rows("SELECT id,billed_day,cents FROM billing WHERE event_id=? ORDER BY id"),
        "logs":rows("SELECT day,stage,status FROM pipeline_logs WHERE event_id=? ORDER BY id")
    }


def queued_for_billing(snapshot, as_of):
    return any(log["stage"]=="billing" and log["status"]=="queued" and log["day"]<=as_of
               for log in snapshot["logs"])


def classify(s,cfg,as_of):
    r=s["raw"]
    if r["units"] is None or not s["mediated"] or not s["rated"]:
        return []
    current=s["rated"][0]
    due=r["day"]+cfg.grace_days
    visible=[b for b in s["bills"] if b["billed_day"]<=as_of]
    findings=[]
    if s["mediated"][0]["quantity"]!=r["units"]:
        findings.append("unit")
    elif current["tariff_id"]!=r["tariff_id"] or (current["quota_used"]==r["quota"] and current["cents"]!=r["expected"]):
        findings.append("tariff")
    elif current["quota_used"]!=r["quota"]:
        findings.append("quota")
    if len(visible)>1:
        findings.append("duplicate")
    if as_of>=due and not any(b["billed_day"]<=due for b in visible):
        if queued_for_billing(s,as_of) or visible:
            findings.append("late")
        elif as_of>=r["day"]+cfg.loss_days:
            findings.append("missing")
    return findings


def inspect(db,scope,kind):
    cfg,rows=get_rows(db,scope)
    snapshots=[snapshot(db,r) for r in rows]
    findings={str(s["raw"]["id"]):classify(s,cfg,scope.as_of) for s in snapshots}
    if kind=="controls":
        facts=[]
        for s in snapshots:
            r=s["raw"]
            current=s["rated"][0] if s["rated"] else {}
            bills=[b for b in s["bills"] if b["billed_day"]<=scope.as_of]
            facts.append([r["id"],r["units"],s["mediated"][0]["quantity"] if s["mediated"] else None,
                          r["tariff_id"],current.get("tariff_id"),r["quota"],current.get("quota_used"),
                          r["expected"],current.get("cents"),len(bills),r["day"]+cfg.grace_days,
                          min((b["billed_day"] for b in bills),default=None),
                          queued_for_billing(s,scope.as_of)])
        data={"clock":scope.as_of,"columns":"event units_ref units_seen tariff_ref tariff_seen quota_ref quota_seen cents_ref cents_rated postings due first_post queued",
              "facts":facts,"findings":findings,
              "loss_day":{str(s["raw"]["id"]):s["raw"]["day"]+cfg.loss_days for s in snapshots}}
    elif kind=="journals":
        data={"logs":{str(s["raw"]["id"]):[[l["day"],l["stage"],l["status"]] for l in s["logs"] if l["day"]<=scope.as_of][-12:]
                      for s in snapshots}}
    elif kind=="schema":
        data={"lineage":"raw_usage.id → mediated.event_id → rated.event_id → billing.event_id",
              "units":["seconds","messages","KiB"],"money":"MAD cents","grace_days":cfg.grace_days}
    elif kind=="impact":
        lines=[]
        for s in snapshots:
            r=s["raw"]
            if r["expected"] is None:
                continue
            due=sum(b["cents"] for b in s["bills"] if b["billed_day"]<=min(scope.as_of,r["day"]+cfg.grace_days))
            now=sum(b["cents"] for b in s["bills"] if b["billed_day"]<=scope.as_of)
            lines.append([r["id"],r["expected"],due,now])
        data={"rows":lines,"due_loss":sum(max(0,e-d) for _,e,d,_ in lines),
              "due_overcharge":sum(max(0,d-e) for _,e,d,_ in lines),
              "current_loss":sum(max(0,e-n) for _,e,_,n in lines),
              "current_overcharge":sum(max(0,n-e) for _,e,_,n in lines)}
    else:
        raise Unsafe("Unsupported evidence kind")
    return Proof(id=stable(kind,scope.model_dump(),data),kind=kind,data=data)


def change(db, s, kinds, as_of):
    r=s["raw"]
    event=r["id"]
    if not kinds or r["expected"] is None or not s["rated"]:
        raise Unsafe("Unverified event or missing source evidence")
    if set(kinds)&{"unit","tariff","quota"}:
        db.execute("UPDATE mediated SET quantity=? WHERE event_id=?",(r["units"],event))
        db.execute("UPDATE rated SET tariff_id=?,quota_used=?,cents=? WHERE event_id=?",
                   (r["tariff_id"],r["quota"],r["expected"],event))
    if len(s["bills"])>1 and "duplicate" not in kinds:
        raise Unsafe("Future or unexplained duplicate postings")
    if "duplicate" in kinds:
        keep=min(s["bills"],key=lambda b:(b["billed_day"],b["id"]))
        db.execute("DELETE FROM billing WHERE event_id=? AND id<>?",(event,keep["id"]))
    if "missing" in kinds:
        if s["bills"]:
            raise Unsafe("A posting already exists or is scheduled")
        db.execute("INSERT INTO billing(event_id,billed_day,cents) VALUES (?,?,?)",(event,as_of,r["expected"]))
    elif "late" in kinds and s["bills"]:
        # Advance a scheduled posting. Preserve the dates of settled postings.
        db.execute("UPDATE billing SET billed_day=? WHERE event_id=? AND billed_day>?",(as_of,event,as_of))
    elif "late" in kinds:
        db.execute("INSERT INTO billing(event_id,billed_day,cents) VALUES (?,?,?)",(event,as_of,r["expected"]))
    db.execute("UPDATE billing SET cents=? WHERE event_id=?",(r["expected"],event))


def work(db, scope):
    cfg,rows=get_rows(db,scope)
    before=[snapshot(db,r) for r in rows]
    kinds=[classify(s,cfg,scope.as_of) for s in before]
    if any(not k for k in kinds):
        raise Unsafe("At least one event has insufficient evidence")
    return rows,before,kinds


def verify(before, after, scope):
    out=[]
    for a,b in zip(before,after,strict=True):
        r=a["raw"]
        if (b["raw"]!=r or b["mediated"]!=[{"quantity":r["units"]}]
                or b["rated"]!=[{"tariff_id":r["tariff_id"],"quota_used":r["quota"],"cents":r["expected"]}]
                or len(b["bills"])!=1 or b["bills"][0]["cents"]!=r["expected"]
                or b["bills"][0]["billed_day"]>scope.as_of):
            raise Unsafe("Correction invariant failed")
        previous=sum(x["cents"] for x in a["bills"] if x["billed_day"]<=scope.as_of)
        out.append([r["id"],previous,r["expected"],r["expected"]-previous])
    return out


def simulation(db,scope):
    # In-memory copy is disposable and the source handle may be read-only.
    with closing(sqlite3.connect(":memory:")) as scratch:
        scratch.row_factory=sqlite3.Row
        db.backup(scratch)
        scratch.execute("PRAGMA foreign_keys=ON")
        rows,before,kinds=work(scratch,scope)
        for s,k in zip(before,kinds,strict=True):
            change(scratch,s,k,scope.as_of)
        after=[snapshot(scratch,r) for r in rows]
        lines=verify(before,after,scope)
    version=stable(scope.model_dump(),before)
    def business_values(snapshot):
        return {key:snapshot[key] for key in ("mediated","rated","bills")}

    changes=[{"event":old["raw"]["id"],"before":business_values(old),"after":business_values(new)}
             for old,new in zip(before,after,strict=True)]
    data={"version":version,"proposal_id":stable("proposal",scope.model_dump(),version),
          "families":sorted({k for group in kinds for k in group}),
          "findings":{str(r["id"]):sorted(k) for r,k in zip(rows,kinds,strict=True)},
          "lines":lines,"changes":changes,
          "changed":before!=after,"delta_cents":sum(r[-1] for r in lines)}
    return Proof(id=stable("simulation",scope.model_dump(),data),kind="simulation",data=data)
