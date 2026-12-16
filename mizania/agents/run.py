"""Native operator CLI with a version-bound interrupt/resume workflow."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from gate0.llm import MODEL
from gate0.tracking import configure, mlflow
from mizania.data import connect

from .contracts import Budget, EvaluationIntake, HumanDecision
from .domain import investigation_scope
from .graph import build
from .provider import DecisionProvider, ProviderSettings, create_provider
from .transactions import compensate


def run(root,thread,incidents=(),*,as_of=None,mode="multi",budget=None,hint="",decision=None,
        intake: EvaluationIntake | None=None, provider: DecisionProvider | None=None,
        llm_settings: ProviderSettings | None=None,resume=False):
    db=root/"operations.sqlite"
    if mode not in ("multi","single","deterministic") or (mode=="deterministic" and intake is None and decision is None):
        raise ValueError("Unknown investigator mode")
    if provider is not None and llm_settings is not None:
        raise ValueError("Specify a provider or its settings")
    if resume and (decision is not None or intake is not None or incidents or llm_settings is not None):
        raise ValueError("A continuation uses the persisted intake and provider configuration")
    if (provider is not None or llm_settings is not None) and (mode!="multi" or decision is not None):
        raise ValueError("Provider configuration applies to strict multi-agent investigations")
    if mode=="multi" and decision is None and not resume:
        mode="multi_strict"
        if provider is None:
            provider=create_provider(llm_settings or ProviderSettings())
    configure(root/"phase2_tracking","phase2")
    mlflow.langchain.autolog(log_traces=True)
    config={"configurable":{"thread_id":thread},"recursion_limit":30}
    with SqliteSaver.from_conn_string(str(root/"phase2_checkpoints.sqlite")) as saver:
        graph=build(db,saver,provider)
        prior=graph.get_state(config)
        if resume:
            if (prior.values.get("mode")!="multi_strict" or not prior.next or prior.interrupts
                or any(node in ("human","apply") for node in prior.next)):
                raise ValueError("No pending strict investigation before the human approval gate")
            settings=ProviderSettings.model_validate(prior.values["provider_settings"])
            if provider is None:
                provider=create_provider(settings)
            elif provider.settings!=settings:
                raise ValueError("Provider settings differ from the persisted investigation")
            graph=build(db,saver,provider)
            payload=None
        elif decision is None:
            if prior.values:
                raise ValueError("Thread ID already used")
            if intake is None:
                with connect(db) as conn:
                    scope,symptoms,triggers=investigation_scope(conn,incidents,as_of)
                limits=budget or Budget()
            else:
                scope,symptoms,triggers=intake.scope,intake.symptoms,intake.triggers
                if (set(triggers)!={str(event) for event in scope.events}
                    or set(symptoms)!={family for families in triggers.values() for family in families}):
                    raise ValueError("Intake trigger coverage does not match scope")
                limits=intake.budget
            payload={"scope":scope.model_dump(),"symptoms":symptoms,"triggers":triggers,"hint":hint[:100],"mode":mode,
                     "budget":limits.model_dump(),"deadline":time.time()+limits.seconds,"status":"running",
                     "roles":[],"evidence":{},"contradictions":[],"llm_calls":0,"mcp_calls":0,
                     "rounds":0,"repairs":0,"tokens":0,"measurements":[],"errors":[]}
            if provider is not None:
                payload["provider_settings"]=provider.settings.model_dump()
        else:
            if prior.interrupts:
                proposal=prior.values["proposal"]
                if (decision.proposal_id,decision.version)!=(proposal["proposal_id"],proposal["version"]):
                    raise ValueError("Approval identity or version mismatch")
                payload=Command(resume=decision.model_dump())
            elif prior.next==("apply",) and prior.values.get("human")==decision.model_dump() and decision.approve:
                payload=None
            else:
                raise ValueError("No pending human decision")
        if provider is not None and not (provider.settings.tool_calling and provider.settings.structured_outputs):
            raise ValueError("Strict investigations require native tool calling and JSON Schema outputs")
        with mlflow.start_span(name="Telecom investigation") as span:
            span.set_inputs({"thread":thread,"resumed":resume or decision is not None})
            architecture=prior.values.get("mode",mode)
            settings=prior.values.get("provider_settings") or (provider.settings.model_dump() if provider else {})
            span.set_attributes({"investigation.id":thread,"architecture":architecture,
                "prompt.version":hashlib.sha256(Path(__file__).with_name("graph.py").read_bytes()).hexdigest(),
                "model.provider":settings.get("provider","ollama") if architecture!="deterministic" else "none",
                "model.name":settings.get("model",MODEL) if architecture!="deterministic" else "none",
                "model.threads":settings.get("threads",2),"model.context":settings.get("context",4096),
                "model.temperature":settings.get("temperature",0),"model.seed":settings.get("seed",7)})
            result=graph.invoke(payload,config)
            result.pop("__interrupt__",None)
            span.set_outputs(result)
            tid=span.trace_id
        mlflow.flush_trace_async_logging()
        trace=mlflow.get_trace(tid)
        if trace is None:
            raise RuntimeError("The MLflow trace could not be read back")
        return result | {"trace_id":tid,"investigation_id":thread,"trace_tokens":trace.info.token_usage,
                         "spans":[s.name for s in trace.data.spans]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("thread")
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--incident",action="append")
    group.add_argument("--decision")
    group.add_argument("--resume",action="store_true")
    group.add_argument("--compensate")
    p.add_argument("--mode",choices=["multi","single"],default="multi")
    p.add_argument("--as-of",type=int)
    p.add_argument("--hint",default="")
    p.add_argument("--budget",default="{}")
    p.add_argument("--llm-config",type=Path)
    a=p.parse_args()
    if a.compensate:
        result={"status":compensate(a.root/"operations.sqlite",a.compensate)}
    else:
        result=run(a.root,a.thread,a.incident,as_of=a.as_of,mode=a.mode,hint=a.hint,
                   budget=Budget.model_validate_json(a.budget),
                   llm_settings=ProviderSettings.model_validate_json(a.llm_config.read_text()) if a.llm_config else None,
                   resume=a.resume,
                   decision=HumanDecision.model_validate_json(a.decision) if a.decision else None)
    print(json.dumps(result))


if __name__=="__main__":
    main()
