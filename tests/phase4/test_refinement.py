import json
from types import SimpleNamespace

import httpx
import pytest

from mizania.agents import domain
from mizania.agents.contracts import OperationalDiagnosis
from mizania.agents.provider import OpenAICompatible, ProviderError, ProviderSettings, create_provider
from mizania.app import observability


def settings(**changes):
    return ProviderSettings.model_validate({"provider":"openai_compatible","model":"controlled-test",
                                            "endpoint":"http://127.0.0.1:18799/v1",**changes})


def response(message, **extra):
    return httpx.Response(200,json={"choices":[{"message":message,"finish_reason":"stop"}],
                                    "usage":{"prompt_tokens":80,"completion_tokens":12},**extra})


@pytest.mark.parametrize("native",[True,False])
def test_openai_compatible_wire_contract(monkeypatch,native):
    monkeypatch.setenv("MIZAN_TEST_KEY","controlled-secret")
    s=settings(api_key_env="MIZAN_TEST_KEY",top_p=0.8)
    tools=[{"type":"function","function":{"name":"inspect_logs","parameters":{"type":"object"}}}] if native else []
    schema=None if native else OperationalDiagnosis.model_json_schema()

    def handler(request):
        assert str(request.url)=="http://127.0.0.1:18799/v1/chat/completions"
        assert request.headers["Authorization"]=="Bearer controlled-secret"
        body=json.loads(request.content)
        assert body["messages"]==[{"role":"user","content":"controlled evidence"}]
        assert body["max_completion_tokens"]==24 and body["top_p"]==0.8
        if native:
            assert body["tools"]==tools and body["parallel_tool_calls"] is False
            assert body["tool_choice"]=="required" and "response_format" not in body
            return response({"tool_calls":[{"type":"function","function":{"name":"inspect_logs","arguments":"{}"}}]})
        assert body["response_format"]["json_schema"]["schema"]==schema and "tools" not in body
        return response({"content":'{"evidence":"C","claims":[]}'})

    adapter=OpenAICompatible(s,transport=httpx.MockTransport(handler))
    result=adapter.decide("controlled evidence",timeout=2,max_tokens=24,schema=schema,tools=tools)
    assert result.metrics["prompt_eval_count"]==80 and result.metrics["eval_count"]==12
    assert "controlled-secret" not in s.model_dump_json()
    if native:
        assert result.tool_calls==[{"name":"inspect_logs","args":{}}] and not result.invalid_tool_calls
    else:
        assert not OperationalDiagnosis.model_validate_json(result.content).claims


def test_openai_compatible_failures_are_explicit(monkeypatch):
    def no_request(request):
        pytest.fail("Invalid configuration must fail before HTTP")

    adapter=OpenAICompatible(settings(tool_calling=False),transport=httpx.MockTransport(no_request))
    with pytest.raises(ProviderError,match="decision mode"):
        adapter.decide("test",timeout=1,max_tokens=20,schema=None,tools=[{"type":"function"}])
    monkeypatch.delenv("MIZAN_MISSING_KEY",raising=False)
    adapter=OpenAICompatible(settings(api_key_env="MIZAN_MISSING_KEY"),transport=httpx.MockTransport(no_request))
    with pytest.raises(ProviderError,match="Missing API key"):
        adapter.decide("test",timeout=1,max_tokens=20,schema={},tools=[])
    with pytest.raises(ValueError,match="explicitly enabled HTTPS"):
        settings(endpoint="https://example.test/v1")
    assert isinstance(create_provider(settings()),OpenAICompatible)
    remote=OpenAICompatible(settings(),transport=httpx.MockTransport(lambda _:httpx.Response(400,json={"error":"private body"})))
    with pytest.raises(ProviderError,match=r"^Chat Completions returned HTTP 400$"):
        remote.decide("test",timeout=1,max_tokens=20,schema={"type":"object"},tools=[])


def test_openai_compatible_requires_usage_and_handles_invalid_calls():
    def adapter(reply):
        return OpenAICompatible(settings(),transport=httpx.MockTransport(lambda _:reply))
    with pytest.raises(ProviderError,match="missing token usage"):
        adapter(httpx.Response(200,json={"choices":[{"message":{"content":"{}"}}]})).decide(
            "test",timeout=1,max_tokens=20,schema={"type":"object"},tools=[])
    reply=response({"tool_calls":[{"type":"function","function":{"name":"inspect_logs","arguments":"bad JSON"}}]})
    result=adapter(reply).decide("test",timeout=1,max_tokens=20,schema=None,tools=[{"type":"function"}])
    assert result.invalid_tool_calls and not result.tool_calls
    with pytest.raises(ProviderError,match="token limits"):
        adapter(response({"content":"{}"})).decide("test",timeout=1,max_tokens=2,schema={"type":"object"},tools=[])


@pytest.mark.parametrize("stage,day,queued,expected",[
    ("rating", 4, False, "missing"), ("billing", 6, False, "missing"), ("billing", 4, True, "late"),
])
def test_controls_billing_queue_matches_independent_classification(monkeypatch,stage,day,queued,expected):
    row={"id":1,"day":0,"units":2,"tariff_id":1,"quota":0,"expected":12}
    data={"raw":row,"mediated":[{"quantity":2}],"rated":[{"tariff_id":1,"quota_used":0,"cents":12}],
          "bills":[],"logs":[{"stage":stage,"day":day,"status":"queued"}]}
    cfg=SimpleNamespace(grace_days=2,loss_days=5)
    monkeypatch.setattr(domain,"get_rows",lambda *_:(cfg,[row]))
    monkeypatch.setattr(domain,"snapshot",lambda *_:data)
    scope=domain.Scope(incident_id="a"*24,events=[1],as_of=5)
    proof=domain.inspect(None,scope,"controls")
    assert proof.data["facts"][0][-1] is queued
    assert proof.data["findings"]=={"1":[expected]}


def test_telemetry_uses_only_recorded_events_and_measurements():
    state={"transitions":[{"node":"cause","next":"supervisor"}],
           "measurements":[{"agent":"cause","step":1,"eval_count":12},
                           {"agent":"cause","step":1,"error":"timeout"},
                           {"eval_count":500}],
           "tool_history":[{"tool":"inspect_logs","node":"cause","step":1,"proof":"proof-id"}],
           "hypothesis_history":[{"verified":False,"step":1}],
           "contradictions":[{"step":1}]}
    counts=observability.metrics(state)
    assert counts["unattributed_llm_records"]==1 and counts["revisions"]==0
    assert counts["agents"]==[{"agent":"Causal analysis","interventions":1,"llm_calls":2,"llm_errors":1,
                              "output_tokens":12,"output_tokens_measured_calls":1,"mcp_calls":1,"mcp_errors":0}]
    rows=observability.timeline(state)
    assert len(rows)==1 and "MCP inspect_logs · proof-id" in rows[0]["actions"]
    assert len(rows[0]["actions"])==3
