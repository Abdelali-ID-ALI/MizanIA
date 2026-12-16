import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mizania.app import store
from mizania.app.api import create_app
from mizania.app.setup import install
from mizania.app.worker import process
from mizania.data import connect
from mizania.evaluation.fixtures import digest, prepare


BASE = "http://127.0.0.1"


def test_queue_is_persistent_and_exclusive(tmp_path):
    store.initialize(tmp_path)
    first = store.enqueue(tmp_path, "controlled", None, None)
    with pytest.raises(store.Conflict):
        store.enqueue(tmp_path, "operational", "incident", store.MODELS[0])
    store.initialize(tmp_path)
    assert store.active(tmp_path)==first
    store.update(tmp_path,first["id"],"completed")
    assert store.enqueue(tmp_path,"controlled",None,None)["id"]!=first["id"]


@pytest.mark.integration
def test_controlled_lifecycle_with_real_mcp_and_reopened_api(tmp_path):
    path = Path(".runtime/phase3-frozen/inputs/case-07")
    if not path.is_dir():
        cfg = json.loads(Path("configs/phase3.json").read_text())
        cfg["scenarios"] = cfg["scenarios"][:7]
        cfg["common_count"] = 7
        config_path = tmp_path/"config.json"
        config_path.write_text(json.dumps(cfg))
        frozen = tmp_path/"frozen"
        prepare(frozen,config_path)
        path = frozen/"inputs/case-07"
    root = tmp_path/"app"
    install(root,path,path)
    before = digest(root/"operations"/"operations.sqlite")
    with TestClient(create_app(root),base_url=BASE) as api:
        assert api.get("/health").status_code==200
        assert api.post("/investigations",json={"mode":"controlled"},headers={"Origin":"http://external.test"}).status_code==403
        job = api.post("/investigations",json={"mode":"controlled"})
        assert job.status_code==202
        record = job.json()
        assert api.post("/investigations",json={"mode":"controlled"}).status_code==409
    process(root,record)
    route = "/investigations/"+record["id"]
    with TestClient(create_app(root),base_url=BASE) as api:
        detail = api.get(route).json()
        assert detail["pending_human"] and detail["state"]["status"]=="pending"
        assert [h["verified"] for h in detail["state"]["hypothesis_history"]]==[False,True]
        assert detail["state"]["mcp_calls"]==6
        trace_id = detail["trace_ids"]["Investigation"]
        assert api.get(f"{route}/traces/{trace_id}").status_code==200
        proposal = api.get(route+"/simulation").json()["proposal"]
        command = {k:proposal[k] for k in ("proposal_id","version")} | {"approve":True}
        assert api.post(route+"/compensation",json=command).status_code==409
        assert api.post(route+"/decision",json=command|{"version":"wrong"}).status_code==409
        assert api.post(route+"/decision",json=command).json()["status"]=="applied"
        assert api.post(route+"/decision",json=command).json()["transaction_status"]=="applied"
        assert api.post(route+"/compensation",json=command).json()["status"]=="compensated"
        assert api.post(route+"/compensation",json=command).json()["status"]=="compensated"
        audit = api.get("/audit",params={"job_id":record["id"]}).json()
        assert [r["action"] for r in audit["corrections"]]==["compensated","applied","approved","pending"]
    assert digest(root/"operations"/"operations.sqlite")==before
    with connect(root/"operations"/"operations.sqlite") as db:
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='correction_proposals'").fetchone() is None
