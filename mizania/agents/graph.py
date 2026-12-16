"""Bounded supervisor, specialists and trusted write boundary."""
import json
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from gate0.tracking import mlflow

from . import mcp, transactions
from .contracts import (Audit, Budget, Diagnosis, HumanDecision, OperationalDiagnosis,
                        Proof, Scope, Selection, Strategy, ToolArgs)
from .provider import DecisionProvider, ProviderError, default_provider

ROLE_TOOLS={
    "reconcile":("reconcile_chain","inspect_schema","inspect_logs"),
    "cause":("reconcile_chain","inspect_logs"),
    "finance":("quantify_impact","simulate_repair")
}
DESCRIPTIONS={role:text for role,text in [
    ("reconcile","Collect lineage or processing journals"),
    ("cause","Determine and verify the cause using operational evidence"),
    ("finance","Measure impact and simulate a repair"),
    ("audit","Review the before/after proposal")
]}


class State(TypedDict,total=False):
    scope:dict
    symptoms:list[str]
    hint:str
    mode:str
    budget:dict
    status:str
    route:str
    deadline:float
    roles:list[str]
    transitions:list[dict]
    evidence:dict
    hypothesis:dict
    contradictions:list[dict]
    diagnosis:dict
    triggers:dict[str,list[str]]
    factual_findings:dict
    evidence_gaps:dict
    impact:dict
    simulation:dict
    audit_result:dict
    audit_history:list[dict]
    proposal:dict
    human:dict
    llm_calls:int
    mcp_calls:int
    rounds:int
    tokens:int
    measurements:list[dict]
    errors:list[str]
    repairs:int
    provider_settings:dict
    delegations:list[dict]
    tool_history:list[dict]
    hypothesis_history:list[dict]
    review_count:int
    review_pending:str
    strategy:dict
    abstention:str


class Limited(ValueError):
    pass


@mlflow.trace(name="Investigation model decision")
def ask(s, prompt, schema=None, choices=(), actions=(), causes=(), *, provider=None):
    budget=Budget.model_validate(s["budget"])
    left=s["deadline"]-time.time()
    if left<=0 or s["llm_calls"]>=budget.llm or s["tokens"]>=budget.tokens:
        raise Limited("Model budget exhausted")
    s["llm_calls"]+=1
    if schema is OperationalDiagnosis:
        limit=max(96,32*len(s["scope"]["events"]))
    else:
        limit=96 if schema is Diagnosis else 48
    format_schema=None
    tools=[]
    if schema:
        format_schema=schema.model_json_schema()
        if actions:
            format_schema["properties"]["action"]["enum"]=list(actions)
        if causes:
            format_schema["properties"]["cause"]["enum"]=list(causes)
    else:
        tools=[{"type":"function","function":{"name":k,"description":mcp.TOOLS[k][0],
                                               "parameters":ToolArgs.model_json_schema()}} for k in choices]
    adapter=provider if provider is not None else default_provider
    settings=adapter.settings
    prediction=min(limit,settings.output_limit,budget.tokens-s["tokens"])
    metadata={"task":schema.__name__ if schema else "tool_selection","output_limit":prediction}
    if s["mode"]=="multi_strict":
        metadata.update(agent=s.get("_node"),step=len(s.get("transitions",[]))+1)
    try:
        if (schema and not settings.structured_outputs) or (tools and not settings.tool_calling):
            raise ProviderError("Provider does not support the requested decision mode")
        msg=adapter.decide(prompt,timeout=min(settings.timeout,left),max_tokens=prediction,
                           schema=format_schema,tools=tools)
    except ProviderError as exc:
        s["measurements"].append(metadata | {"error":str(exc)[:300]})
        raise
    metrics=msg.metrics | metadata
    s["measurements"].append(metrics)
    s["tokens"]+=(metrics.get("eval_count") or 0)
    if time.time()>s["deadline"] or s["tokens"]>budget.tokens:
        raise Limited("Inference exceeded the time or output token budget")
    if schema:
        try:
            if msg.tool_calls or msg.invalid_tool_calls:
                raise ValueError("Unexpected tool call in a structured decision")
            decision=schema.model_validate_json(msg.content)
        except ValueError:
            metrics["malformed"]=True
            if schema in (Diagnosis,OperationalDiagnosis) or s["repairs"]:
                raise
            s["repairs"]+=1
            s["errors"].append("Malformed structured model response; one repair attempted")
            return ask(s,prompt+" Return only the requested JSON fields.",schema,choices,actions,causes,provider=provider)
        if s["mode"]=="multi_strict":
            metrics["decision"]=decision.model_dump()
        return decision
    metrics["selected_tool"]=None
    if msg.invalid_tool_calls or len(msg.tool_calls)!=1:
        metrics["error"]="Expected one valid native tool call"
        raise ValueError("Exactly one valid native tool call is required")
    tool=msg.tool_calls[0]
    try:
        if tool.get("name") not in choices:
            raise ValueError("Tool outside the role allowlist")
        ToolArgs.model_validate(tool.get("args"))
    except ValueError:
        metrics["error"]="Tool name or arguments failed validation"
        raise
    metrics["selected_tool"]=tool["name"]
    return tool["name"]


def build(path,saver,provider: DecisionProvider | None=None):
    traced_rpc=mlflow.trace(mcp.call,name="Telecom MCP stdio",span_type="TOOL")

    def read(s,name,actor="control",selected=False):
        budget=Budget.model_validate(s["budget"])
        left=s["deadline"]-time.time()
        if left<=0 or s["mcp_calls"]>=budget.mcp:
            raise Limited("MCP budget exhausted")
        s["mcp_calls"]+=1
        record={"tool":name,"actor":actor,"selected_by_agent":selected}
        if s["mode"]=="multi_strict":
            record.update(node=s.get("_node"),step=len(s.get("transitions",[]))+1)
            s["tool_history"]=[*s.get("tool_history",[]),record]
        try:
            p=traced_rpc(path,Scope.model_validate(s["scope"]),name,{},timeout=min(20,left))
        except (ValueError, OSError, RuntimeError) as exc:
            record["error"]=f"{type(exc).__name__}: {str(exc)[:300]}"
            raise
        record["proof"]=p.id
        s["evidence"][p.kind]=p.model_dump()
        return p

    def abstain(s,reason):
        s.update(status="insufficient",route="end",abstention=reason)

    def strict_dispatch(s):
        if s.get("review_pending"):
            allowed=("cause","stop")
            goal=f"{s['review_pending']} Choose cause to collect complementary evidence once, or stop."
        elif not s.get("diagnosis"):
            allowed=("cause",) if s["evidence"] else ("cause","reconcile")
            goal=("Choose cause when you can investigate using controls. Choose reconcile first when "
                  "you need lineage, schema or processing journals.")
        elif not s.get("simulation"):
            allowed=("finance",)
            goal="Use the verified event claims to propose and simulate a correction strategy."
        else:
            allowed=("audit",)
            goal="Review the financial strategy, impact and simulation before human approval."
        selected=allowed[0] if len(allowed)==1 else ask(
            s,f"Supervisor. {goal} Available roles: {allowed}. "
              f"Operational alerts: {s['symptoms']}. Evidence available: {list(s['evidence'])}.",
            Selection,actions=allowed,provider=provider).action
        if selected not in allowed:
            raise ValueError("Supervisor chose an unavailable transition")
        s["delegations"]=[*s.get("delegations",[]),{"role":selected,"goal":goal,
                            "evidence":{kind:p["id"] for kind,p in s["evidence"].items()},
                            "selected_by_agent":len(allowed)>1,"step":len(s.get("transitions",[]))+1}]
        if selected=="stop":
            abstain(s,s.get("review_pending") or "Supervisor stopped the investigation")
        else:
            s.update(route=selected,rounds=s["rounds"]+1)

    def dispatch(s):
        budget=Budget.model_validate(s["budget"])
        if s["rounds"]>=budget.rounds:
            raise Limited("Investigation round budget exhausted")
        if s["mode"]=="multi_strict":
            strict_dispatch(s)
            return
        options=[]
        if not s.get("diagnosis"):
            options.append("cause")
            if not s["evidence"] and not s.get("hypothesis"):
                options.append("reconcile")
        elif not s.get("simulation"):
            options.append("finance")
        elif not s.get("audit_result"):
            options.append("audit")
        instruction="Route this telecom incident. Choose one allowed action or stop if insufficient."
        if s["mode"]=="single":
            instruction="You own all investigation stages. Select your next allowed action, or stop if insufficient."
        verified=s.get("diagnosis")
        diagnosis_text=f"Verified cause: {verified['cause']}." if verified else "Collect evidence before any repair."
        observed=s["evidence"].get("controls")
        clean=observed and not any(observed["data"]["findings"].values())
        allowed=[*options,"stop"] if clean or not options else options
        prompt=(f"{instruction} Symptoms={s['symptoms']}. {diagnosis_text} "
                f"Available={[(role,DESCRIPTIONS[role]) for role in options]}.")
        selected=allowed[0] if s["mode"]=="deterministic" or len(allowed)==1 else ask(s,prompt,Selection,actions=allowed).action
        if selected=="stop":
            s.update(status="insufficient",route="end")
        elif selected not in options:
            raise ValueError("Supervisor chose a transition outside the verified state")
        else:
            s["rounds"]+=1
            s["route"]=selected

    def reconcile(s):
        strict=s["mode"]=="multi_strict"
        name=ask(s,"Call one tool to reconcile network-to-billing lineage for this incident.",
                 choices=ROLE_TOOLS["reconcile"],provider=provider if strict else None)
        read(s,name,"reconcile",True)
        s["route"]="supervisor"

    def assess(s):
        scoped_events={str(event) for event in s["scope"]["events"]}
        triggers=s.get("triggers",{})
        proof=s["evidence"]["controls"]
        findings={event:sorted(kinds) for event,kinds in proof["data"]["findings"].items()}
        s["factual_findings"]={event:{"families":kinds,"proof":proof["id"]}
                               for event,kinds in findings.items()}
        gaps={event:sorted(set(triggers.get(event,[]))-set(findings.get(event,[])))
              for event in scoped_events if not findings.get(event)
              or not set(triggers.get(event,[]))<=set(findings[event])}
        if set(findings)!=scoped_events:
            gaps["scope"]="Event coverage differs from the incident"
        s["evidence_gaps"]=gaps
        return proof,findings

    def needs_review(s,reason):
        if s.get("review_count",0):
            abstain(s,reason)
        else:
            s.update(review_pending=reason,route="supervisor")

    def strict_cause(s):
        review=s.get("review_pending")
        prior={kind:p["id"] for kind,p in s["evidence"].items()}
        if review:
            s.update(review_count=1,review_pending=None)
        choices=tuple(name for name in ROLE_TOOLS["cause"] if mcp.TOOLS[name][1] not in prior)
        if not choices and review:
            choices=ROLE_TOOLS["cause"]
        selected=None
        if choices:
            selected=ask(s,"Causal specialist. Call one tool to investigate these operational alerts "
                         f"{s['symptoms']}. Already available: {list(prior)}. "
                         f"{review or 'Choose operational controls when no evidence is available.'}",
                         choices=choices,provider=provider)
            read(s,selected,"cause",True)
        if "controls" not in s["evidence"] or (review and s["evidence"]["controls"]["id"]==prior.get("controls")
                                               and selected!="reconcile_chain"):
            read(s,"reconcile_chain")
        proof,findings=assess(s)
        current={kind:p["id"] for kind,p in s["evidence"].items()}
        if review and prior==current:
            abstain(s,"Complementary investigation produced no new evidence")
            return
        if s["evidence_gaps"]:
            needs_review(s,"Operational controls do not cover all scoped events and triggers")
            return
        observations=proof["data"]
        journals=s["evidence"].get("journals",{}).get("data",{}).get("logs",{})
        latest={event:rows[-2:] for event,rows in journals.items()}
        facts=[]
        for (event,units_ref,units,tariff_ref,tariff,quota_ref,quota,cents_ref,cents,
             postings,due,first,queued) in observations["facts"]:
            facts.append(f"Event {event}: expected units {units_ref}, observed {units}; expected tariff "
                         f"{tariff_ref}, observed {tariff}; expected quota {quota_ref}, observed {quota}; "
                         f"expected cents {cents_ref}, rated {cents}. Billing postings observed: {postings}; "
                         f"due day {due}, first posting day {first}, queued for billing {queued}, "
                         f"loss day {observations['loss_day'][str(event)]}.")
        prompt=("Causal specialist. Return evidence C and a claims list of {event,families} for every affected "
                "event. Include only families with a supporting discrepancy. Use an empty list when unsupported. "
                "For rating choose unit for quantity mismatch, otherwise tariff for wrong tariff ID or "
                "wrong cents with matching quota, otherwise quota for a quota mismatch. "
                "For billing choose duplicate for more than one posting. If no posting arrived by the due day, "
                "choose late once due when a posting is visible or billing is queued, or missing at or after "
                "its loss day when neither is present. An event may have both "
                f"a rating and a billing issue. C at day {observations['clock']}. "+" ".join(facts))
        if review:
            prompt+=f" Previous claim: {s.get('hypothesis')}. The verifier rejected it. Reconsider it with new evidence."
        if latest:
            prompt+=" Last two journal entries per event (day, stage, status): "+json.dumps(latest,separators=(",",":"))
        try:
            opinion=ask(s,prompt,OperationalDiagnosis,provider=provider)
        except Limited:
            raise
        except ValueError as exc:
            s["errors"].append(f"Malformed causal claim: {str(exc)[:300]}")
            needs_review(s,"Causal specialist did not return a valid claim")
            return
        s["hypothesis"]=opinion.model_dump()
        claims={str(item.event):sorted(item.families) for item in opinion.claims}
        agrees=len(claims)==len(opinion.claims) and claims==findings
        s["hypothesis_history"]=[*s.get("hypothesis_history",[]),
                                 {"claim":s["hypothesis"],"proofs":current,"verified":agrees,
                                  "step":len(s.get("transitions",[]))+1}]
        if not agrees:
            s["contradictions"].append({"claim":claims,"supported":findings,"proof":proof["id"],
                                        "step":len(s.get("transitions",[]))+1})
            needs_review(s,"Causal claim and independent controls disagree")
            return
        families=sorted({f for kinds in claims.values() for f in kinds})
        s["diagnosis"]={"claims":claims,"cause":families[0] if len(families)==1 else "multiple",
                        "certainty":"confirmed","technical_root_cause":"unknown",
                        "evidence":[current[k] for k in ("controls","journals") if k in current],
                        "families":families,"resolution_mode":"agent_supported","llm_hypothesis_correct":True}
        s["route"]="supervisor"

    def root_cause(s):
        if s["mode"]=="multi_strict":
            strict_cause(s)
            return
        tool_prompt="Select and call the most relevant evidence tool for patterns " + str(s["symptoms"])
        selected="reconcile_chain" if s["mode"]=="deterministic" else ask(s,tool_prompt,choices=ROLE_TOOLS["cause"])
        if mcp.TOOLS[selected][1] not in s["evidence"]:
            read(s,selected)
        if "controls" not in s["evidence"]:
            read(s,"reconcile_chain")

        proof,findings=assess(s)
        if s["evidence_gaps"] and "journals" not in s["evidence"]:
            # The specialist can collect a new journal proof before rechecking operational controls.
            name="inspect_logs" if s["mode"]=="deterministic" else ask(
                s,"Controls do not cover the incident. Call the new journal evidence tool.",
                choices=("inspect_logs",))
            read(s,name)
            read(s,"reconcile_chain")
            proof,findings=assess(s)
        if s["evidence_gaps"]:
            s.update(status="insufficient",route="end")
            return

        actual={family for kinds in findings.values() for family in kinds}
        expected=next(iter(actual)) if len(actual)==1 else "multiple"
        if s.get("hint") and s["hint"] not in actual:
            s["contradictions"].append({"analyst_hypothesis":s["hint"],"supported":expected,
                                         "proof":proof["id"]})
        observations=proof["data"]
        prompt=("Propose a hypothesis for proof C. Return one family, or multiple with a complete family list. "
                "Use unknown if uncertain. Cite C. Candidate symptoms: "+str(s["symptoms"])+
                ". Fields: "+observations["columns"]+". Rows: "+
                json.dumps(observations["facts"][:4],separators=(",",":")))
        hypothesis=None
        try:
            if s["mode"]!="deterministic":
                hypothesis=ask(s,prompt,Diagnosis)
        except Limited:
            raise
        except ValueError:
            s["errors"].append("Malformed causal hypothesis; continued with factual verification")
        if hypothesis:
            s["hypothesis"]=hypothesis.model_dump()
        agreed=bool(hypothesis and hypothesis.cause==expected and
                    (expected!="multiple" or set(hypothesis.families)==actual))
        if not agreed and s["mode"]!="deterministic":
            s["contradictions"].append({"claimed":hypothesis.cause if hypothesis else None,
                                         "supported":expected,"proof":proof["id"]})
        s["diagnosis"]={"cause":expected,"certainty":"confirmed","technical_root_cause":"unknown",
                        "evidence":[proof["id"]],"families":sorted(actual),
                        "resolution_mode":("deterministic_only" if s["mode"]=="deterministic" else
                                           "agent_supported" if agreed else "deterministic_assisted"),
                        "llm_hypothesis_correct":None if s["mode"]=="deterministic" else agreed}
        s["route"]="supervisor"

    def finance(s):
        strict=s["mode"]=="multi_strict"
        prompt="Call one tool to quantify this billing discrepancy and prepare a safe before/after repair."
        if strict:
            prompt+=f" Verified diagnosis: {s['diagnosis']['families']}."
        name="quantify_impact" if s["mode"]=="deterministic" else ask(s,prompt,
            choices=ROLE_TOOLS["finance"],provider=provider if strict else None)
        read(s,name,"finance",strict)
        for tool in ROLE_TOOLS["finance"]:
            if mcp.TOOLS[tool][1] not in s["evidence"]:
                read(s,tool)
        sim=s["evidence"]["simulation"]
        impact=s["evidence"]["impact"]
        imap={r[0]:(r[1],r[3]) for r in impact["data"]["rows"]}
        lines=sim["data"]["lines"]
        diagnosed={event:fact["families"] for event,fact in s["factual_findings"].items()}
        scoped=set(s["scope"]["events"])
        if (not sim["data"]["changed"] or set(imap)!=scoped
            or {line[0] for line in lines}!=scoped or len(lines)!=len(scoped)
            or sim["data"]["findings"]!=diagnosed
            or any(imap.get(event)!=(after,before) for event,before,after,_ in lines)
            or sim["data"]["families"]!=s["diagnosis"]["families"]):
            abstain(s,"Financial impact and simulation disagree with scope or diagnosis")
            return
        if strict:
            delta=sim["data"]["delta_cents"]
            if (delta!=impact["data"]["current_loss"]-impact["data"]["current_overcharge"]
                or delta!=sum(after-before for _,before,after,_ in lines)
                or any(change!=after-before for _,before,after,change in lines)):
                abstain(s,"Financial correction totals disagree with independent calculations")
                return
            families=set(s["diagnosis"]["families"])
            billing=families & {"duplicate","missing","late"}
            rating=families & {"tariff","quota","unit"}
            required="both" if billing and rating else "billing" if billing else "rating"
            opinion=ask(s,"Financial specialist. Propose a strategy using simulation S. Choose billing "
                        "for posting defects, rating for rating or mediation defects (with downstream "
                        "propagation), both if both need direct repair, or abstain. "
                        f"Verified event claims: {s['diagnosis']['claims']}. Simulation net change: "
                        f"{sim['data']['delta_cents']} cents.",Strategy,provider=provider)
            s["strategy"]={"action":opinion.action,"evidence":[sim["id"],impact["id"]],
                           "verified":opinion.action==required}
            if opinion.action!=required:
                abstain(s,"Financial strategy abstained or failed independent verification")
                return
        s["impact"]=impact
        s["simulation"]=sim
        s["route"]="supervisor"

    def audit(s):
        sim=s["simulation"]["data"]
        impact=s["impact"]["data"]
        strict=s["mode"]=="multi_strict"
        prompt=("Review the simulation, not human authorization. Decision rule: accept when all checks pass; "
                "recheck only if a check is missing; reject if a check fails. Proof S: reference and after agree "
                f"for all {len(sim['lines'])} events. Required net correction "
                f"{impact['current_loss']-impact['current_overcharge']} cents; verified simulation "
                f"{sim['delta_cents']} cents.")
        if strict:
            prompt+=f" Verified finance strategy: {s['strategy']['action']}. Event lines: {sim['lines']}. Cite S."
        else:
            prompt+=" All checks PASS. Cite S."
        opinion=Audit(verdict="accept",evidence="S") if s["mode"]=="deterministic" else ask(
            s,prompt,Audit,provider=provider if strict else None)
        s["audit_result"]=opinion.model_dump()
        s["audit_history"]=[*s.get("audit_history",[]), opinion.model_dump()]
        if opinion.verdict=="recheck":
            old_controls=s["evidence"]["controls"]["id"]
            current_controls=read(s,"reconcile_chain")
            current_simulation=read(s,"simulate_repair")
            if current_controls.id==old_controls and current_simulation.id==s["simulation"]["id"]:
                s.update(status="audit_rejected",route="end")
                return
            for key in ("diagnosis","simulation","impact","audit_result","strategy"):
                s.pop(key,None)
            s["evidence"].clear()
            s["route"]="supervisor"
        elif opinion.verdict=="accept":
            s["audit_result"]["evidence"]=[s["simulation"]["id"]]
            s["route"]="validate"
        else:
            s.update(status="audit_rejected",route="end")

    def validate(s):
        if time.time()>s["deadline"]:
            raise Limited("Deadline before validation")
        scope=Scope.model_validate(s["scope"])
        p=transactions.register(path,scope,Proof.model_validate(s["simulation"]))
        s.update(proposal=p,status="pending",route="human")

    def human(s):
        advice=HumanDecision.model_validate(interrupt(s["proposal"]))
        if (advice.proposal_id,advice.version)!=(s["proposal"]["proposal_id"],s["proposal"]["version"]):
            raise ValueError("Approval identity or version mismatch")
        route="apply" if advice.approve else "end"
        return {"human":advice.model_dump(),"status":transactions.decide(path,advice),"route":route,
                "transitions":[*s.get("transitions",[]),{"node":"human","next":route}]}

    def apply(s):
        return {"status":transactions.apply(path,s["proposal"]["proposal_id"]),"route":"end",
                "transitions":[*s.get("transitions",[]),{"node":"apply","next":"end"}]}

    def step(fn, name):
        def node(state):
            s=dict(state)
            s["_node"]=name
            if name not in ("supervisor","validate"):
                s["roles"]=[*s["roles"],"single" if s["mode"]=="single" else name]
            try:
                fn(s)
            except Limited as e:
                s["errors"].append(str(e))
                s.update(status="budget_exhausted",route="end")
            except (ValueError, OSError, RuntimeError) as e:
                s["errors"].append(f"{type(e).__name__}: {str(e)[:400]}")
                if s["mode"]=="multi_strict":
                    s["abstention"]=f"{name} failed before a verifiable proposal"
                status="budget_exhausted" if time.time()>=s["deadline"] else "insufficient"
                s.update(status=status,route="end")
            s["transitions"]=[*s.get("transitions",[]),{"node":name,"next":s["route"]}]
            # Explicit nulls allow recheck to clear checkpoint channels.
            return {k:s.get(k) for k in State.__annotations__ if k in state or k in s}
        return node

    def router(s):
        return s["route"]

    graph=StateGraph(State)
    for name,fn in (("supervisor",dispatch),("reconcile",reconcile),("cause",root_cause),
                    ("finance",finance),("audit",audit),("validate",validate)):
        graph.add_node(name,step(fn,name))
    graph.add_node("human",human)
    graph.add_node("apply",apply)
    graph.add_edge(START,"supervisor")
    graph.add_conditional_edges("supervisor",router,{k:k for k in ROLE_TOOLS | {"audit":None}} | {"end":END})
    for node,allowed in {
        "reconcile":("supervisor",), "cause":("supervisor",), "finance":("supervisor",),
        "audit":("supervisor","validate"), "validate":("human",), "human":("apply",), "apply":()
    }.items():
        graph.add_conditional_edges(node,router,{target:target for target in allowed} | {"end":END})
    return graph.compile(checkpointer=saver)
