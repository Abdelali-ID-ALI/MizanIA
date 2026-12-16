"""Single-record billing fixture and trusted, transactional human operations."""
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class RecordArgs(Strict):
    record_id: int = Field(gt=0)


class Record(RecordArgs):
    billed: int
    expected: int | None
    version: int


class Evidence(Record):
    delta: int | None


class Proposal(Record):
    proposal_id: str


class Decision(Strict):
    proposal_id: str
    version: int
    approve: bool


def directory():
    return Path(os.environ.get("MIZAN_DATA", ".runtime/data")).resolve()


@contextmanager
def connection(write=False):
    path = directory() / "billing.sqlite"
    uri = path.as_uri() + ("?mode=rwc" if write else "?mode=ro")
    with closing(sqlite3.connect(uri, uri=True, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        with db:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db


def init():
    directory().mkdir(parents=True, exist_ok=True)
    with connection(True) as db:
        db.execute("CREATE TABLE IF NOT EXISTS billing(id INTEGER PRIMARY KEY, billed INTEGER NOT NULL, version INTEGER NOT NULL) STRICT")
        db.execute("CREATE TABLE IF NOT EXISTS usage(id INTEGER PRIMARY KEY, units INTEGER NOT NULL, rate INTEGER NOT NULL) STRICT")
        db.execute("CREATE TABLE IF NOT EXISTS proposals(pid TEXT PRIMARY KEY, id INTEGER, version INTEGER, billed INTEGER, expected INTEGER, status TEXT) STRICT")
        db.execute("CREATE TABLE IF NOT EXISTS audit(pid TEXT, event TEXT, at TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(pid,event)) STRICT")
        db.executemany("INSERT OR IGNORE INTO billing VALUES(?,?,1)", [(1, 80), (2, 200), (3, 50), (4, 110)])
        db.executemany("INSERT OR IGNORE INTO usage VALUES(?,?,?)", [(1, 5, 20), (2, 10, 20), (4, 4, 25)])
        db.execute("""CREATE TRIGGER IF NOT EXISTS usage_revision AFTER UPDATE ON usage
                      BEGIN UPDATE billing SET version=version+1 WHERE id IN (NEW.id,OLD.id); END""")


def read_record(record_id, db):
    row = db.execute("""SELECT b.id AS record_id,b.billed,b.version,u.units*u.rate AS expected
        FROM billing b LEFT JOIN usage u ON b.id=u.id WHERE b.id=?""", (record_id,)).fetchone()
    if row is None:
        raise ValueError("Unknown billing record")
    return Record.model_validate(dict(row))


def evidence(record_id):
    with connection() as db:
        r = read_record(record_id, db)
    return Evidence(**r.model_dump(), delta=None if r.expected is None else r.expected - r.billed)


def event(db, pid, status):
    db.execute("UPDATE proposals SET status=? WHERE pid=?", (status, pid))
    db.execute("INSERT INTO audit(pid,event) VALUES(?,?)", (pid, status))


def prepare(pid, proof):
    with connection(True) as db:
        current = read_record(proof.record_id, db)
        if current.expected is None or not proof.delta or current.model_dump() != proof.model_dump(exclude={"delta"}) or proof.delta != current.expected-current.billed:
            raise ValueError("Simulation disagrees with current inputs")
        proposal = Proposal(**current.model_dump(), proposal_id=pid)
        row = db.execute("SELECT * FROM proposals WHERE pid=?", (pid,)).fetchone()
        if row is None:
            db.execute("INSERT INTO proposals VALUES(?,?,?,?,?,?)", (pid, current.record_id, current.version, current.billed, current.expected, "pending"))
            event(db, pid, "pending")
        elif (row["id"], row["version"], row["billed"], row["expected"]) != (current.record_id, current.version, current.billed, current.expected):
            raise ValueError("Proposal identity collision")
        return proposal


def decide(decision):
    with connection(True) as db:
        row = db.execute("SELECT * FROM proposals WHERE pid=? AND version=?", (decision.proposal_id, decision.version)).fetchone()
        if row is None:
            raise ValueError("Approval identity mismatch")
        status = "approved" if decision.approve else "rejected"
        if row["status"] == "pending":
            event(db, decision.proposal_id, status)
        elif row["status"] != status:
            raise ValueError("Decision already final")
        return status


def change(pid, compensate=False):
    required, target = ("applied", "compensated") if compensate else ("approved", "applied")
    with connection(True) as db:
        row = db.execute("SELECT * FROM proposals WHERE pid=?", (pid,)).fetchone()
        if row is None:
            raise ValueError("Unknown proposal")
        if row["status"] == target:
            return target
        if row["status"] != required:
            raise ValueError("Operation requires " + required)
        r = read_record(row["id"], db)
        before, after = (row["expected"], row["billed"]) if compensate else (row["billed"], row["expected"])
        if r.version != row["version"] + int(compensate) or (r.billed, r.expected) != (before, row["expected"]):
            if compensate:
                raise ValueError("Compensation conflict")
            event(db, pid, "stale")
            return "stale"
        db.execute("UPDATE billing SET billed=?, version=version+1 WHERE id=?", (after, r.record_id))
        event(db, pid, target)
        return target
