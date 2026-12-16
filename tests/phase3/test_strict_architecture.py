"""Controlled model decisions over operational SQLite, with no model server."""
import json
from pathlib import Path
from shutil import copyfile

import pytest

from mizania.agents import domain, mcp, transactions
from mizania.agents.contracts import Budget, EvaluationIntake, HumanDecision
from mizania.agents.provider import ProviderError, ProviderSettings, Reply
from mizania.agents.run import run
from mizania.data import connect
from mizania.evaluation.fixtures import prepare
from mizania.evaluation.strict_smoke import observed

INPUTS=Path(".runtime/phase3-frozen/inputs")


class ScriptedProvider:
    settings=ProviderSettings(provider="test",model="scripted",endpoint="fixture",timeout=30.0)

    def __init__(self,*decisions):
        self.decisions=iter(decisions)
        self.requests=[]

    def decide(self,prompt,*,timeout,max_tokens,schema,tools):
        self.requests.append((prompt,schema,tools))
        assert 0<timeout<=30 and 0<max_tokens<=self.settings.output_limit
        decision=next(self.decisions)
        if isinstance(decision,BaseException):
            raise decision
        if isinstance(decision,str):
            assert schema is None
            assert decision in {spec["function"]["name"] for spec in tools}
            return Reply("",[{"name":decision,"args":{}}],[],{"eval_count":1})
        assert schema and not tools
        return Reply(json.dumps(decision),[],[],{"eval_count":1})


@pytest.fixture
def transport(monkeypatch):
    calls=[]

    def inspect(path,scope,name,args,timeout):
        calls.append(name)
        with connect(path) as db:
            return domain.simulation(db,scope) if name=="simulate_repair" else domain.inspect(db,scope,mcp.TOOLS[name][1])

    monkeypatch.setattr(mcp,"call",inspect)
    return calls


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    if INPUTS.is_dir():
        return INPUTS
    directory=tmp_path_factory.mktemp("strict-inputs")
    config=json.loads(Path("configs/phase3.json").read_text())
    config["scenarios"]=config["scenarios"][:10]
    config["common_count"]=10
    path=directory/"config.json"
    path.write_text(json.dumps(config))
    prepare(directory/"frozen",path)
    return directory/"frozen"/"inputs"


def copy_case(inputs,tmp_path,case):
    root=inputs/case
    copyfile(root/"operations.sqlite",tmp_path/"operations.sqlite")
    return EvaluationIntake.model_validate_json((root/"request.json").read_text())


def claims(*rows):
    return {"evidence":"C","claims":[{"event":event,"families":families} for event,families in rows]}


def test_delegation_revision_and_persistent_approval(inputs,tmp_path,transport):
    request=copy_case(inputs,tmp_path,"case-07")
    first,second=request.scope.events
    provider=ScriptedProvider({"action":"reconcile"},"inspect_schema",
        "reconcile_chain",claims((first,["missing"]),(second,["quota"])),{"action":"cause"},
        "inspect_logs",claims((first,["missing"]),(second,["tariff"])),"simulate_repair",
        {"action":"both","evidence":"S"},{"verdict":"accept","evidence":"S"})
    db=tmp_path/"operations.sqlite"
    before=observed(db,request.scope)
    result=run(tmp_path,"revision",intake=request,provider=provider)
    assert result["mode"]=="multi_strict" and result["status"]=="pending"
    assert result["provider_settings"]["model"]=="scripted"
    assert result["roles"]==["reconcile","cause","cause","finance","audit"]
    assert [item["verified"] for item in result["hypothesis_history"]]==[False,True]
    assert result["delegations"][1]["evidence"]["schema"]
    assert result["contradictions"][0]["claim"][str(second)]==["quota"]
    assert result["diagnosis"]["claims"]=={str(first):["missing"],str(second):["tariff"]}
    assert result["strategy"]["action"]=="both"
    assert transport==["inspect_schema","reconcile_chain","inspect_logs","reconcile_chain","simulate_repair","quantify_impact"]
    assert "Previous claim:" in provider.requests[6][0] and "journal entries" in provider.requests[6][0]
    assert before==observed(db,request.scope)
    proposal=result["proposal"]
    with pytest.raises(domain.Unsafe,match="Approval is required"):
        transactions.apply(db,proposal["proposal_id"])
    wrong=HumanDecision(proposal_id=proposal["proposal_id"],version="wrong",approve=True)
    with pytest.raises(ValueError,match="mismatch"):
        run(tmp_path,"revision",decision=wrong)
    assert before==observed(db,request.scope)
    decision=HumanDecision(proposal_id=proposal["proposal_id"],version=proposal["version"],approve=True)
    complete=run(tmp_path,"revision",decision=decision)
    assert complete["status"]=="applied" and complete["llm_calls"]==len(provider.requests)==10
    assert transactions.apply(db,proposal["proposal_id"])=="applied"
    after=observed(db,request.scope)
    # A recovered posting can remain late relative to its original due date.
    assert after[str(first)]["families"]==["late"]
    assert not after[str(second)]["families"]
    for event,_,expected,_ in result["simulation"]["data"]["lines"]:
        assert [bill["cents"] for bill in after[str(event)]["billing"]]==[expected]
    assert transactions.compensate(db,proposal["proposal_id"])=="compensated"
    assert before==observed(db,request.scope)


@pytest.mark.parametrize("failure",["wrong_claim","empty_claim","strategy","gap","mcp","llm","budget"])
def test_cannot_propose_after_unverified_investigation(inputs,tmp_path,transport,monkeypatch,failure):
    request=copy_case(inputs,tmp_path,"case-10" if failure=="gap" else "case-02")
    event=request.scope.events[0]
    first=[{"action":"cause"},"reconcile_chain"]
    if failure in ("wrong_claim","empty_claim"):
        claim=claims((event,["tariff"])) if failure=="wrong_claim" else claims()
        decisions=[*first,claim,{"action":"cause"},"inspect_logs",claim]
    elif failure=="gap":
        decisions=[*first,{"action":"cause"},"inspect_logs"]
    elif failure=="strategy":
        decisions=[*first,claims((event,["duplicate"])),"quantify_impact",{"action":"rating","evidence":"S"}]
    elif failure=="llm":
        decisions=[ProviderError("provider unavailable")]
    else:
        decisions=first
        if failure=="mcp":
            def disconnected(*args,**kwargs):
                raise OSError("MCP disconnected")
            monkeypatch.setattr(mcp,"call",disconnected)
        else:
            request.budget=Budget(llm=1)
    provider=ScriptedProvider(*decisions)
    db=tmp_path/"operations.sqlite"
    before=observed(db,request.scope)
    result=run(tmp_path,"failure",intake=request,provider=provider)
    assert result["status"]==("budget_exhausted" if failure=="budget" else "insufficient")
    assert not result.get("proposal") and before==observed(db,request.scope)
    if failure in ("wrong_claim","empty_claim","gap"):
        assert not result.get("diagnosis") and result["review_count"]==1
    if failure=="strategy":
        assert not result["strategy"]["verified"]
    if failure=="mcp":
        assert result["tool_history"][0]["tool"]=="reconcile_chain"
    if failure in ("mcp","llm","budget"):
        assert result["errors"]


def test_resume_investigation_from_completed_cause_checkpoint(inputs,tmp_path,transport):
    request=copy_case(inputs,tmp_path,"case-02")
    event=request.scope.events[0]
    interrupted=ScriptedProvider({"action":"cause"},"reconcile_chain",claims((event,["duplicate"])),
                                 KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path,"interrupted",intake=request,provider=interrupted)
    assert transport==["reconcile_chain"]
    continued=ScriptedProvider("quantify_impact",{"action":"billing","evidence":"S"},
                               {"verdict":"accept","evidence":"S"})
    result=run(tmp_path,"interrupted",resume=True,provider=continued)
    assert result["status"]=="pending" and result["llm_calls"]==6
    assert result["diagnosis"]["claims"]=={str(event):["duplicate"]}
    assert transport==["reconcile_chain","quantify_impact","simulate_repair"]
    with pytest.raises(ValueError,match="human approval gate"):
        run(tmp_path,"interrupted",resume=True,provider=continued)
