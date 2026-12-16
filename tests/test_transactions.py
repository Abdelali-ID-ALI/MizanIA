import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest
from gate0 import store

pytestmark = pytest.mark.unit


def pending():
    return store.prepare("p", store.evidence(1))


def decision(p, approve=True):
    return store.Decision(proposal_id=p.proposal_id, version=p.version, approve=approve)


def events():
    with store.connection() as db:
        return [r[0] for r in db.execute("SELECT event FROM audit ORDER BY rowid")]


def test_concurrent_application_and_compensation(fixture):
    p = pending()
    with pytest.raises(ValueError):
        store.change("p")
    store.decide(decision(p))
    with ThreadPoolExecutor(2) as workers:
        assert list(workers.map(store.change, ["p", "p"])) == ["applied"] * 2
    assert (store.evidence(1).billed, store.evidence(1).version) == (100, 2)
    assert store.change("p", compensate=True) == "compensated"
    assert (store.evidence(1).billed, store.evidence(1).version) == (80, 3)
    assert events() == ["pending", "approved", "applied", "compensated"]


def test_reject(fixture):
    p = pending()
    with pytest.raises(ValueError):
        store.decide(decision(p).model_copy(update={"version": 99}))
    assert store.decide(decision(p, False)) == "rejected"
    with pytest.raises(ValueError):
        store.change("p")
    assert store.evidence(1).billed == 80
    assert events() == ["pending", "rejected"]


def test_stale(fixture):
    p = pending()
    with store.connection(True) as db:
        db.execute("UPDATE billing SET billed=71,version=version+1 WHERE id=1")
    store.decide(decision(p))
    assert store.change("p") == "stale"
    assert store.evidence(1).billed == 71
    assert events()[-1] == "stale"


def test_sql_rollback(fixture):
    store.decide(decision(pending()))
    with store.connection(True) as db:
        db.execute("""CREATE TRIGGER fault BEFORE INSERT ON audit WHEN NEW.event='applied'
                      BEGIN SELECT RAISE(ABORT,'audit fault'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="audit fault"):
        store.change("p")
    assert (store.evidence(1).billed, store.evidence(1).version) == (80, 1)
    assert events() == ["pending", "approved"]


def test_usage_revision_invalidates_simulation(fixture):
    p = pending()
    with store.connection(True) as db:
        db.execute("UPDATE usage SET rate=rate+1 WHERE id=1")
        db.execute("UPDATE usage SET rate=rate-1 WHERE id=1")
    store.decide(decision(p))
    assert store.change("p") == "stale"
    assert store.evidence(1).billed == p.billed
