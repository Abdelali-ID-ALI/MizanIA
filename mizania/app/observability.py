"""Read agent telemetry from checkpoint records without reconstructing missing events."""
from collections import Counter

ROLES = {"supervisor":"Supervisor","reconcile":"Reconciliation","cause":"Causal analysis",
         "finance":"Finance","audit":"Audit","validate":"Verification","human":"Human decision",
         "apply":"Transaction","end":"End"}

RESPONSIBILITIES = (
    ("Supervisor","Delegate on current evidence and route to bounded follow-up when warranted."),
    ("Reconciliation","Collect scoped lineage, schema or processing journals."),
    ("Causal analysis","Form and revise operational hypotheses, then submit claims for independent checks."),
    ("Finance","Measure impact, simulate the repair and propose a verified strategy."),
    ("Audit","Review the strategy and simulation before transaction controls and human authorization."),
)

ARCHITECTURE = """
digraph {
    rankdir=LR; node [shape=box style="rounded,filled" fillcolor="#e6eff6"];
    supervisor [label="Supervisor"];
    reconcile [label="Reconciliation"]; cause [label="Causal analysis"];
    finance [label="Finance"]; audit [label="Audit"];
    validate [label="Independent verification"]; human [label="Human approval"];
    apply [label="Transaction"]; end [label="Stop"];
    supervisor -> {reconcile cause finance audit end};
    {reconcile cause finance audit} -> supervisor [style=dashed label="return or review"];
    audit -> validate -> human;
    human -> apply [label="approve"]; human -> end [label="reject"];
    apply -> end;
}
"""


def timeline(state):
    rows = [{"step":index,"from":ROLES.get(t["node"],t["node"]),
             "next":ROLES.get(t["next"],t["next"]),
             "actions":[]} for index,t in enumerate(state.get("transitions",[]),1)]
    indexed = {row["step"]:row["actions"] for row in rows}
    for key,format_action in (
        ("delegations",lambda r:f"Delegate to {ROLES.get(r['role'],r['role'])} "
                               f"({'model selection' if r['selected_by_agent'] else 'graph rule'})"),
        ("tool_history",lambda r:f"MCP {r['tool']} · "+
                                 (r.get("proof") or r.get("error") or "no proof recorded")),
        ("hypothesis_history",lambda r:"Hypothesis verified" if r["verified"] else "Hypothesis blocked"),
        ("contradictions",lambda r:"Independent controls contradicted the claim"),
    ):
        for item in state.get(key,[]):
            if item.get("step") in indexed:
                indexed[item["step"]].append(format_action(item))
    return rows


def metrics(state):
    measurements=state.get("measurements",[])
    tools=state.get("tool_history",[])
    delegations=state.get("delegations",[])
    counts=Counter(t["node"] for t in state.get("transitions",[]))
    agents=[]
    for role in list(ROLES)[:5]:
        calls=[m for m in measurements if m.get("agent")==role]
        owned_tools=[t for t in tools if t.get("node")==role]
        intervention=counts[role]
        if not intervention:
            continue
        row={"agent":ROLES[role],"interventions":intervention}
        if calls:
            row.update(llm_calls=len(calls),llm_errors=sum(bool(m.get("error") or m.get("malformed")) for m in calls))
            for field,label in (("prompt_eval_count","input_tokens"),("eval_count","output_tokens"),("seconds","llm_seconds")):
                samples=[m[field] for m in calls if m.get(field) is not None]
                if samples:
                    row[label]=round(sum(samples),3)
                    row[label+"_measured_calls"]=len(samples)
        if owned_tools:
            row.update(mcp_calls=len(owned_tools),mcp_errors=sum(bool(t.get("error")) for t in owned_tools))
        agents.append(row)
    hypotheses=state.get("hypothesis_history",[])
    return {"delegations":sum(d["role"]!="stop" for d in delegations),
            "model_delegations":sum(d["role"]!="stop" and d["selected_by_agent"] for d in delegations),
            "transitions":sum(counts.values()), "hypotheses":len(hypotheses),
            "revisions":sum(a.get("claim")!=b.get("claim") for a,b in zip(hypotheses,hypotheses[1:])),
            "contradictions":len(state.get("contradictions",[])),
            "followups":state.get("review_count",0),"agents":agents,
            "tools":dict(Counter(t["tool"] for t in tools)),
            "unattributed_llm_records":sum(not m.get("agent") for m in measurements),
            "unattributed_mcp_records":sum(not t.get("node") for t in tools)}
