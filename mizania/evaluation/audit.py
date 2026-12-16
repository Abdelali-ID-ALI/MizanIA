"""Read-only trace and host-resource export for the evaluation scorecard."""
import argparse
import json
import re
from pathlib import Path

from mizania.data import connect
from .worker import save


def audit(root):
    results={}
    for path in sorted((root/"runs").glob("*/*/result.json")):
        data=json.loads(path.read_text())
        trace_ids=[part["trace_id"] for part in (data["start"],data.get("final"))
                   if part and part.get("trace_id")]
        with connect(path.parent/"phase2_tracking"/"mlflow.sqlite") as db:
            traces={}
            for tid in trace_ids:
                row=db.execute("SELECT status, execution_time_ms FROM trace_info WHERE request_id=?",(tid,)).fetchone()
                if row is None:
                    raise AssertionError(f"Missing MLflow trace {tid}")
                trace_spans=db.execute("SELECT name,content FROM spans WHERE trace_id=?",(tid,)).fetchall()
                traces[tid]={"status":row["status"],"milliseconds":row["execution_time_ms"],
                             "spans":len(trace_spans),"model_spans":sum(r["name"]=="ChatOllama" for r in trace_spans),
                             "mcp_spans":sum(r["name"]=="Telecom MCP stdio" for r in trace_spans)}
                if not trace_spans:
                    raise AssertionError(f"Empty trace {tid}")
            if db.execute("PRAGMA quick_check").fetchone()[0]!="ok":
                raise AssertionError(path.parent)
        results.setdefault(data["case"],{})[data["architecture"]]=traces

    resources=[]
    for path in sorted((root/"watchdog").glob("*/*/*.memory.jsonl")):
        lines=path.read_text().splitlines()
        records=[json.loads(line) for line in lines if line.strip()]
        samples=[row for row in records if "available_bytes" in row]
        shutdown=next((r for r in records if r["phase"]=="shutdown"),None)
        if not samples:
            continue
        log=path.with_name(path.name.replace(".memory.jsonl",".pytest.txt"))
        text=log.read_text() if log.exists() else ""
        ollama_log=path.with_name(path.name.replace(".memory.jsonl",".ollama.log"))
        ollama=ollama_log.read_text() if ollama_log.exists() else ""
        resources.append({"case":path.name.split(".")[0],"attempt":path.parent.name,
                          "mlflow_interrupt_callback_warnings":text.count("MlflowLangchainTracer.on_interrupt callback"),
                          "mlflow_resume_callback_warnings":text.count("MlflowLangchainTracer.on_resume callback"),
                          "samples":len(samples),"shutdown":shutdown,
                          "observed_threads":sorted({int(m) for m in re.findall(r"n_threads = (\d+)",ollama)}),
                          "observed_contexts":sorted({int(m) for m in re.findall(r"n_ctx_slot = (\d+)",ollama)}),
                          "min_ram_available_bytes":min(r["available_bytes"] for r in samples),
                          "max_swap_used_bytes":max(r["swap_bytes"] for r in samples),
                          "max_full_psi_avg10":max(r["psi_avg10"]["full"] for r in samples)})
    return {"traces":results,"watchdog":resources}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("report",type=Path)
    args=parser.parse_args()
    save(args.report,audit(args.root))
