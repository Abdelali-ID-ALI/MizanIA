"""Streamlit operator workspace backed entirely by the local application API."""
import os

import httpx
import pandas as pd
import streamlit as st
from mizania.app import observability

BASE = os.getenv("MIZAN_API_URL","http://127.0.0.1:18762")
SECTIONS = ("Revenue Assurance Overview","Incident Management","Multi-Agent Investigation & Recovery",
            "MLOps & LLMOps","Benchmark & Audit")
ROLES = observability.ROLES


def api(path, body=None, params=None):
    try:
        with httpx.Client(base_url=BASE,timeout=10,trust_env=False) as client:
            response = client.get(path,params=params) if body is None else client.post(path,json=body)
            if response.is_error:
                st.error(response.json().get("detail","Request failed"))
                return None
            return response.json()
    except (httpx.HTTPError,ValueError) as exc:
        st.error(f"Local API unavailable · {exc}")
        return None


def display_table(rows):
    if rows:
        st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
    else:
        st.caption("No records available.")


def money(cents):
    return f"{cents/100:,.2f} MAD"


def overview():
    data = api("/kpis")
    if not data:
        return
    totals = data["totals"]
    for column,label,key in zip(st.columns(4),("Expected revenue","Billed revenue","Outstanding loss","Outstanding overcharge"),
                               ("expected_cents","billed_cents","outstanding_loss_cents","outstanding_overcharge_cents")):
        column.metric(label,money(totals.get(key,0)))
    a,b = st.columns([2,1])
    with a:
        st.subheader("Revenue by usage day")
        frame = pd.DataFrame(data["days"]).set_index("day").div(100) if data["days"] else pd.DataFrame()
        if not frame.empty:
            st.line_chart(frame[["expected_cents","billed_cents","historical_due_billed_cents"]]
                          .rename(columns={"expected_cents":"Expected","billed_cents":"Currently billed",
                                           "historical_due_billed_cents":"Billed by original deadline"}),
                          y_label="MAD")
    with b:
        st.subheader("Historical at deadline")
        st.metric("Loss",money(totals.get("historical_loss_cents",0)))
        st.metric("Overcharge",money(totals.get("historical_overcharge_cents",0)))
        st.caption("Outstanding balances are exposure. Recoverability is assessed per verified simulation.")
    st.subheader("Operational incident families")
    if data["families"]:
        st.bar_chart(pd.Series(data["families"],name="Incidents"))
    st.caption(f'{data["incidents"].get("rules",0)} rule incidents · {data["incidents"].get("shadow",0)} shadow-only alerts · {data["unrated_events"]} events outside rated totals')


def incidents():
    mode = st.radio("Signal source",["rules","shadow"],format_func=lambda x:"Operational rules" if x=="rules" else "ML Shadow Mode",
                    horizontal=True)
    if mode=="shadow":
        st.info("Shadow-only signals are observational and cannot start investigations.")
    a,b,c = st.columns(3)
    query = a.text_input("Search incident, family or event")
    family = b.selectbox("Family",["Any","missing","duplicate","tariff","quota","unit","late","iforest"])
    status = c.selectbox("Status",["Any","open","corrected"])
    priority = st.slider("Minimum priority",0,100,0)
    page = st.number_input("Page",min_value=1,value=1,step=1)
    params = {"mode":mode,"query":query,"min_priority":priority,"limit":25,"offset":(page-1)*25}
    if family!="Any":
        params["family"] = family
    if status!="Any":
        params["status"] = status
    data = api("/incidents",params=params)
    if data:
        st.caption(f'{data["total"]} matching records')
        display_table([{key:row[key] for key in ("id","priority","status","symptoms","events","start_day","end_day")}
                       for row in data["items"]])
        if data["items"]:
            selected = st.selectbox("Incident evidence",data["items"],format_func=lambda x:x["id"])
            st.json(selected)


def orchestration(state,next_agents):
    edges = [(row["node"],row["next"]) for row in state.get("transitions",[])]
    actual, design = st.tabs(["Recorded execution", "Architecture and roles"])
    requested = set(next_agents)
    known = set(ROLES)
    lines = ['digraph { rankdir=LR; graph [bgcolor=transparent]; node [shape=box style="rounded,filled"];']
    for node,label in ROLES.items():
        if node in requested:
            color = "#82d9c4"
        elif any(node==start for start,_ in edges):
            color = "#d8e9f1"
        else:
            color = "#f4f5f7"
        lines.append(f'{node} [label="{label}" fillcolor="{color}"];')
    lines.extend(f'{a} -> {b} [label="{i}"];' for i,(a,b) in enumerate(edges,1) if a in known and b in known)
    with actual:
        st.graphviz_chart(" ".join([*lines,"}"]),width="stretch")
        st.caption("Numbered edges are recorded transitions. Green nodes are scheduled by the latest checkpoint.")
        display_table(observability.timeline(state))
    with design:
        st.graphviz_chart(observability.ARCHITECTURE,width="stretch")
        st.caption("Design routes. The execution tab shows the branches recorded for this investigation.")
        display_table([{"role":role,"responsibility":duty} for role,duty in observability.RESPONSIBILITIES])


def inspect_job(job):
    route = f'/investigations/{job["id"]}'
    data = api(route)
    if not data:
        return
    state = data["state"]
    if data["mode"]=="controlled":
        st.warning("Controlled demonstration · Model decisions are scripted. MCP evidence and transactions use an isolated fixture.")
    st.write(f'**{state.get("transaction_status",state.get("status",data["status"]))}** · {job["id"][:12]}')
    if data["error"]:
        st.error(data["error"])
    if state.get("abstention"):
        st.warning(state["abstention"])
    if state.get("human") and not any(t["node"]=="human" for t in state.get("transitions",[])):
        st.caption("This earlier checkpoint records the operator decision separately from its transition list.")
    if data["next_agents"]:
        st.caption("Scheduled · " + ", ".join(ROLES.get(role,role) for role in data["next_agents"]))
    orchestration(state,data["next_agents"])
    if state.get("diagnosis"):
        diagnosis=state["diagnosis"]
        st.success(f"Verified operational finding · {', '.join(diagnosis['families'])}")
        st.caption(f"Technical root cause · {diagnosis['technical_root_cause']}")
    if state.get("impact"):
        impact=state["impact"]["data"]
        a,b=st.columns(2)
        a.metric("Current loss",money(impact["current_loss"]))
        b.metric("Current overcharge",money(impact["current_overcharge"]))
    if decisions := [m for m in state.get("measurements",[]) if m.get("decision")]:
        with st.expander("Structured agent decisions"):
            display_table([{k:m.get(k) for k in ("step","agent","task","decision")} for m in decisions])
    for key,title in (("delegations","Delegation"),("tool_history","MCP calls"),("hypothesis_history","Hypotheses and revisions"),
                      ("contradictions","Contradictions"),("evidence","Verified and observed proofs"),("evidence_gaps","Evidence gaps"),
                      ("diagnosis","Confirmed operational diagnosis"),("strategy","Correction strategy"),("impact","Financial impact"),
                      ("audit_history","Audit decisions"),("errors","Errors"),("human","Operator decision"),("provider_settings","Model configuration")):
        if state.get(key):
            with st.expander(title):
                st.json(state[key])
    if state.get("proposal"):
        proposal = state["proposal"]
        payload = {key:proposal[key] for key in ("proposal_id","version")}
        with st.expander("Verified simulation",expanded=True):
            sim = api(route+"/simulation")
            if sim:
                st.json(sim)
        if data["pending_human"] and state.get("transaction_status")=="pending":
            yes,no = st.columns(2)
            if yes.button("Approve and apply",key=job["id"]+"approve",type="primary"):
                if api(route+"/decision",payload | {"approve":True}):
                    st.rerun()
            if no.button("Reject",key=job["id"]+"reject"):
                if api(route+"/decision",payload | {"approve":False}):
                    st.rerun()
        if state.get("transaction_status")=="applied" and st.checkbox("Confirm compensation",key=job["id"]+"confirm"):
            if st.button("Apply compensation",key=job["id"]+"compensate"):
                if api(route+"/compensation",payload | {"approve":True}):
                    st.rerun()
        with st.expander("Transaction history"):
            audit = api("/audit",params={"job_id":job["id"]})
            if audit:
                display_table(audit["corrections"])


def recovery():
    choice = st.radio("Investigation mode",["Operational · local Ollama","Controlled · scripted decisions"],horizontal=True)
    controlled = choice.startswith("Controlled")
    if controlled:
        st.info("Combined missing posting and tariff discrepancy · Scripted decisions, fresh fixture copy and real MCP.")
        body = {"mode":"controlled"}
    else:
        incident_id = st.text_input("Operational incident ID")
        model = st.selectbox("Local model",["qwen3:4b-instruct","qwen3.5:4b-q4_K_M"])
        body = {"mode":"operational","incident":incident_id,"model":model}
    if st.button("Queue investigation",type="primary") and api("/investigations",body):
        st.rerun()
    @st.fragment(run_every=3)
    def live_panel():
        jobs = api("/investigations")
        if jobs:
            selected = st.selectbox("Investigation history",jobs,
                                    format_func=lambda row:f'{row["id"][:12]} · {row["mode"]} · {row["status"]}',
                                    key="selected-investigation")
            inspect_job(selected)
    live_panel()


def mlops():
    data = api("/models")
    if data:
        st.info("Isolation Forest · Shadow Mode")
        display_table(data["versions"])
        with st.expander("Historical drift and score distributions",expanded=True):
            st.json(data["frozen_detector"]["monitoring"])
        with st.expander("Operational score snapshot"):
            st.json(data["scores"] if data["scores"] is not None else {})
    jobs = api("/investigations")
    if jobs:
        job = st.selectbox("Investigation telemetry",jobs,format_func=lambda row:f'{row["id"][:12]} · {row["mode"]}')
        route = f'/investigations/{job["id"]}'
        if detail := api(route):
            state = detail["state"]
            if job["mode"]=="controlled":
                st.warning("Controlled demonstration · Decisions were scripted. Token usage is shown only when measured.")
            st.write(f'**Outcome** · {state.get("transaction_status",state.get("status",detail["status"]))}')
            for col,label,key in zip(st.columns(3),("LLM calls","MCP calls","Output tokens"),("llm_calls","mcp_calls","tokens")):
                value=state.get(key,0) if key!="tokens" or any(
                    m.get("eval_count") is not None for m in state.get("measurements",[])) else "—"
                col.metric(label,value)
            telemetry = observability.metrics(state)
            display_table([{key:value for key,value in telemetry.items()
                            if key in {"delegations","model_delegations","transitions","hypotheses","revisions","contradictions","followups"}}])
            display_table(telemetry["agents"])
            if telemetry["tools"]:
                display_table([{"MCP tool":tool,"calls":calls} for tool,calls in telemetry["tools"].items()])
            if telemetry["unattributed_llm_records"] or telemetry["unattributed_mcp_records"]:
                st.caption("Earlier checkpoints contain call records without per-agent attribution.")
            st.json({key:state.get(key) for key in ("provider_settings","measurements","errors","abstention","trace_tokens")})
            if traces := detail["trace_ids"]:
                label = st.selectbox("Trace stage",list(traces))
                trace_id = traces[label]
                st.code(trace_id)
                if st.button("Read MLflow trace"):
                    st.json(api(f"{route}/traces/{trace_id}"))


def benchmark():
    data = api("/benchmark")
    if data:
        st.caption(data["limitations"])
        summary = data["phase3"]["summary"]
        st.dataframe(pd.DataFrame(summary).T, width="stretch")
        with st.expander("Phase 1 detectors and Phase 2.1 historical assisted recovery"):
            st.json({"Phase 1":data["phase1"],"Phase 2.1":data["phase2_1"]})
        with st.expander("Strict Phase 3.1 and 3.2 outcomes"):
            display_table(data["phase3_1_attempts"])
            st.write(data["phase3_2"])
    st.subheader("Operational audit")
    if data := api("/audit"):
        display_table(data["corrections"])
        with st.expander("Incident events"):
            display_table(data["incidents"])


st.set_page_config(page_title="MizanIA · Revenue Assurance",layout="wide",page_icon="◈")
st.html("""<style>
[data-testid="stSidebar"] {border-right:1px solid #dce5e9}
[data-testid="stMetric"] {border:1px solid #dce5e9; border-radius:12px; padding:16px}
h1,h2,h3 {letter-spacing:-0.025em}
.block-container {max-width:1360px;padding-top:2rem}
</style>""")
st.sidebar.title("MizanIA")
section = st.sidebar.radio("Workspace",SECTIONS,label_visibility="collapsed")
st.sidebar.caption("Revenue assurance · MAD")
st.title(section)
dict(zip(SECTIONS,(overview,incidents,recovery,mlops,benchmark)))[section]()
