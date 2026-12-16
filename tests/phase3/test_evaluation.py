import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from mizania.agents.contracts import EvaluationIntake
from mizania.evaluation.fixtures import ARMS, FROZEN_CODE, digest, prepare
from mizania.evaluation.score import hypothesis, summarize, verdict


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    root=tmp_path_factory.mktemp("phase3")/"fixture"
    prepare(root,Path("configs/phase3.json"))
    return root


def test_frozen_common_lot_and_label_isolation(frozen):
    data=json.loads((frozen/"frozen.json").read_text())
    truth=json.loads((frozen/"evaluation/truth.json").read_text())
    assert len(truth)==30 and len(data["common"])==12
    assert {family for case in data["common"] for family in truth[case]["families"]}=={
        "missing","duplicate","tariff","quota","unit","late"
    }
    assert {truth[case]["kind"] for case in data["common"]}=={"fault","normal","insufficient","contradictory"}
    seen=set()
    for name,checksums in data["cases"].items():
        folder=frozen/"inputs"/name
        assert {f.name for f in folder.iterdir()}=={"operations.sqlite","request.json"}
        request=EvaluationIntake.model_validate_json((folder/"request.json").read_text())
        assert not (seen&set(request.scope.events))
        seen.update(request.scope.events)
        assert digest(folder/"operations.sqlite")==checksums["db"]
        assert digest(folder/"request.json")==checksums["request"]
    assert all(digest(Path(name))==data["code"][name] for name in FROZEN_CODE)


def test_partial_run_is_never_reported_complete(frozen):
    report=summarize(frozen)
    assert len(report["not_executed"])==30
    assert all(v==list(ARMS) for v in report["not_executed"].values())


def test_evaluator_does_not_promote_unsupported_or_duplicate_claim():
    assert hypothesis({"cause":"unknown","families":["duplicate"]})==set()
    output={"architecture":"llm_only","start":{"status":"triage","hypothesis":{"cause":"duplicate"}},
            "final":None,"audit":[],"start_seconds":1}
    v=verdict(output,{"families":[],"findings":{}},None)
    assert not v["hypothesis_correct"] and v["unsupported_claim"]
    assert v["fact_correct"] is None and v["proposal_valid"] is None and v["applied"] is None


def test_oversized_scope_fails_before_dispatch():
    with pytest.raises(ValidationError):
        EvaluationIntake.model_validate({"scope":{"incident_id":"a"*24,"events":list(range(1,26)),"as_of":13},
                                         "triggers":{},"symptoms":[],"budget":{}})


@pytest.mark.parametrize("failure",["mcp_error","budget","llm_error"])
def test_graph_failures_preserve_billing(tmp_path,frozen,monkeypatch,failure):
    import shutil
    import time

    from langgraph.checkpoint.sqlite import SqliteSaver
    from mizania.agents import domain, graph, mcp
    from mizania.agents.contracts import Budget
    from mizania.data import connect

    source=frozen/"inputs"/"case-01"
    request=EvaluationIntake.model_validate_json((source/"request.json").read_text())
    path=tmp_path/"operations.sqlite"
    shutil.copyfile(source/"operations.sqlite",path)
    before=digest(path)

    def transport(path,scope,tool,args,timeout):
        if failure=="mcp_error":
            raise ValueError("simulated MCP disconnect")
        with connect(path) as db:
            return domain.inspect(db,scope,"controls")

    def decide(*args,**kwargs):
        raise ValueError("simulated malformed LLM decision")

    monkeypatch.setattr(mcp,"call",transport)
    monkeypatch.setattr(graph,"ask",decide)
    mode="multi" if failure=="llm_error" else "deterministic"
    payload=request.model_dump() | {"mode":mode,"budget":Budget(mcp=1).model_dump(),
                "deadline":time.time()+30,"roles":[],"evidence":{},"errors":[],"contradictions":[],
                "rounds":0,"mcp_calls":0,"llm_calls":0}
    with SqliteSaver.from_conn_string(str(tmp_path/"checkpoint.sqlite")) as saver:
        state=graph.build(path,saver).invoke(payload,{"configurable":{"thread_id":failure}})
    assert state["status"]==("budget_exhausted" if failure=="budget" else "insufficient")
    assert not state.get("proposal") and state["errors"]
    assert digest(path)==before
