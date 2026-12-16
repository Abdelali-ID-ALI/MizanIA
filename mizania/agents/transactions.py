"""Version-bound decisions and transactional writes on the trusted CLI side."""
import json
from contextlib import contextmanager

from mizania.data import connect, log
from mizania.detect import stable
from .contracts import HumanDecision, Proof, Scope
from .domain import Unsafe, change, get_rows, simulation, snapshot, verify, work

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS correction_proposals(
        id TEXT PRIMARY KEY, version TEXT NOT NULL, scope TEXT NOT NULL,
        status TEXT NOT NULL, before_state TEXT, after_version TEXT) STRICT""",
    """CREATE TABLE IF NOT EXISTS correction_audit(
        pid TEXT REFERENCES correction_proposals(id), action TEXT, detail TEXT NOT NULL,
        PRIMARY KEY(pid,action)) STRICT""",
)


@contextmanager
def transaction(path):
    with connect(path,True) as db:
        db.execute("BEGIN IMMEDIATE")
        for sql in SCHEMA:
            db.execute(sql)
        yield db


def record(db,pid,status,detail):
    db.execute("UPDATE correction_proposals SET status=? WHERE id=?",(status,pid))
    db.execute("INSERT INTO correction_audit VALUES (?,?,?)",(pid,status,json.dumps(detail)))


def register(path,scope,proof):
    with connect(path) as db:
        actual = simulation(db,scope)
    if proof!=actual or not actual.data["changed"]:
        raise Unsafe("The proposal differs from fresh simulation or requires no change")
    pid,version = actual.data["proposal_id"],actual.data["version"]
    with transaction(path) as db:
        _,before,_=work(db,scope)
        if stable(scope.model_dump(),before)!=version:
            raise Unsafe("Records changed before checkpoint")
        existing=db.execute("SELECT status FROM correction_proposals WHERE id=?",(pid,)).fetchone()
        if existing is not None and existing["status"]!="pending":
            raise Unsafe("An earlier human decision already resolved this proposal")
        if existing is None:
            db.execute("INSERT INTO correction_proposals VALUES (?,?,?,'pending',NULL,NULL)",(pid,version,scope.model_dump_json()))
            record(db,pid,"pending",actual.data)
    return {"proposal_id":pid,"version":version,"simulation_id":actual.id}


def decide(path,decision: HumanDecision):
    with transaction(path) as db:
        row = db.execute("SELECT * FROM correction_proposals WHERE id=? AND version=?",
                         (decision.proposal_id,decision.version)).fetchone()
        if row is None:
            raise Unsafe("Unknown proposal version")
        status="approved" if decision.approve else "rejected"
        if row["status"]==status:
            return status
        if row["status"]!="pending":
            raise Unsafe("The decision has already been recorded")
        record(db,decision.proposal_id,status,decision.model_dump())
        return status


def apply(path,pid):
    with transaction(path) as db:
        row=db.execute("SELECT * FROM correction_proposals WHERE id=?",(pid,)).fetchone()
        if row is None or row["status"] not in ("approved","applied","stale"):
            raise Unsafe("Approval is required")
        if row["status"]!="approved":
            return row["status"]
        scope=Scope.model_validate_json(row["scope"])
        rows=get_rows(db,scope)[1]
        before=[snapshot(db,r) for r in rows]
        if stable(scope.model_dump(),before)!=row["version"]:
            record(db,pid,"stale",{})
            return "stale"
        _,_,kinds=work(db,scope)
        for s,k in zip(before,kinds,strict=True):
            change(db,s,k,scope.as_of)
            log(db,s["raw"]["id"],scope.as_of,"billing","corrected")
        after=[snapshot(db,r) for r in rows]
        lines=verify(before,after,scope)
        db.execute("UPDATE correction_proposals SET before_state=?,after_version=? WHERE id=?",
                   (json.dumps(before),stable(scope.model_dump(),after),pid))
        record(db,pid,"applied",{"lines":lines,"delta_cents":sum(r[-1] for r in lines)})
        return "applied"


def compensate(path,pid):
    with transaction(path) as db:
        row=db.execute("SELECT * FROM correction_proposals WHERE id=?",(pid,)).fetchone()
        if row is None or row["status"] not in ("applied","compensated"):
            raise Unsafe("Compensation requires an applied correction")
        if row["status"]=="compensated":
            return "compensated"
        scope=Scope.model_validate_json(row["scope"])
        current=[snapshot(db,r) for r in get_rows(db,scope)[1]]
        if stable(scope.model_dump(),current)!=row["after_version"]:
            raise Unsafe("Compensation precondition failed")
        for s in json.loads(row["before_state"]):
            event=s["raw"]["id"]
            db.execute("UPDATE mediated SET quantity=? WHERE event_id=?",(s["mediated"][0]["quantity"],event))
            rated=s["rated"][0]
            db.execute("UPDATE rated SET tariff_id=?,quota_used=?,cents=? WHERE event_id=?",
                       (rated["tariff_id"],rated["quota_used"],rated["cents"],event))
            db.execute("DELETE FROM billing WHERE event_id=?",(event,))
            db.executemany("INSERT INTO billing(id,event_id,billed_day,cents) VALUES (?,?,?,?)",
                           [(b["id"],event,b["billed_day"],b["cents"]) for b in s["bills"]])
            log(db,event,scope.as_of,"billing","compensated")
        record(db,pid,"compensated",{"events":scope.events})
        return "compensated"
