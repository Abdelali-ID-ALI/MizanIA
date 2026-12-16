"""Durable dispatch and checkpoint reads for a single local worker."""
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import fcntl
from langgraph.checkpoint.sqlite import SqliteSaver

from mizania.agents.graph import build
from mizania.data import connect

MODELS = ("qwen3:4b-instruct", "qwen3.5:4b-q4_K_M")


class Conflict(ValueError):
    pass


def root_dir():
    return Path(os.getenv("MIZAN_APP_DATA", ".runtime/phase4")).resolve()


def initialize(root):
    root.mkdir(parents=True, exist_ok=True)
    with connect(root/"jobs.sqlite", True) as db:
        db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS jobs(
            id TEXT PRIMARY KEY, mode TEXT NOT NULL, model TEXT, incident TEXT,
            status TEXT NOT NULL, created REAL NOT NULL, error TEXT
        );
        CREATE UNIQUE INDEX IF NOT EXISTS one_active_job ON jobs((1))
            WHERE status IN ('queued','running');
        """)


@contextmanager
def lock(path):
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Conflict("Another operation holds this lock") from exc
        yield


def enqueue(root, mode, incident, model):
    job_id = uuid4().hex
    with connect(root/"jobs.sqlite", True) as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM jobs WHERE status IN ('queued','running')").fetchone():
            raise Conflict("An investigation is already active")
        db.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,NULL)",
                   (job_id, mode, model, incident, "queued", time.time()))
    return job(root, job_id)


def job(root, job_id):
    with connect(root/"jobs.sqlite") as db:
        row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            raise KeyError(job_id)
        return dict(row)


def list_jobs(root, limit):
    with connect(root/"jobs.sqlite") as db:
        return [dict(row) for row in db.execute("SELECT * FROM jobs ORDER BY created DESC LIMIT ?", (limit,))]


def active(root):
    with connect(root/"jobs.sqlite") as db:
        row = db.execute("SELECT * FROM jobs WHERE status IN ('queued','running')").fetchone()
        return dict(row) if row else None


def update(root, job_id, status, error=None):
    with connect(root/"jobs.sqlite", True) as db:
        db.execute("UPDATE jobs SET status=?,error=? WHERE id=?", (status, error, job_id))


def folder(root, record):
    return root/"investigations"/record["id"]


def data_root(root, record):
    return folder(root, record)/"demo" if record["mode"]=="controlled" else root/"operations"


def checkpoint(root, record):
    data = data_root(root, record)
    path = data/"phase2_checkpoints.sqlite"
    if not path.is_file():
        return None
    with SqliteSaver.from_conn_string(str(path)) as saver:
        graph = build(data/"operations.sqlite", saver)
        state = graph.get_state({"configurable":{"thread_id":record["id"]}})
    return state if state.values else None


def receipt(path):
    return json.loads(path.read_text()) if path.is_file() else None
