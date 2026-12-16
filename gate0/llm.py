"""Local, single-model decisions. Only validated selections can reach MCP."""
import time
from typing import Literal

from langchain_ollama import ChatOllama

from .store import RecordArgs, Strict

MODEL = "qwen3:4b-instruct"
URL = "http://127.0.0.1:11434"
DESCRIPTIONS = {
    "get_billing_record": "Look up one invoice record by ID.",
    "reconcile_record": "Compare rated usage with the bill to investigate a discrepancy.",
    "simulate_correction": "Preview the effect of correcting a bill without writing.",
}
TOOLS = [{"type": "function", "function": {"name": name, "description": description,
          "parameters": RecordArgs.model_json_schema()}} for name, description in DESCRIPTIONS.items()]
SYSTEM = """Select exactly one appropriate tool when requested and a positive integer record ID is provided.
For general questions, invalid or missing IDs, answer without tools. Never guess an ID."""
Name = Literal["get_billing_record", "reconcile_record", "simulate_correction", "none"]


class Selection(Strict):
    name: Name
    record_id: int | None


class Diagnosis(Strict):
    finding: Literal["discrepancy", "balanced", "insufficient"]
    difference_cents: int | None


def model(*, timeout=60, num_predict=96, num_thread=4):
    return ChatOllama(model=MODEL, base_url=URL, num_ctx=4096, num_thread=num_thread, num_gpu=0,
                      temperature=0, reasoning=False, seed=7, num_predict=num_predict, keep_alive="10m",
                      client_kwargs={"timeout": timeout, "trust_env": False})


def measured(runnable, messages):
    start = time.monotonic()
    msg = runnable.invoke(messages)
    meta = msg.response_metadata
    metrics = {k: meta.get(k) for k in ("load_duration", "prompt_eval_count", "eval_count", "eval_duration", "done_reason")}
    metrics["seconds"] = round(time.monotonic() - start, 3)
    return msg, metrics


def select(prompt, mode="native"):
    messages = [("system", SYSTEM), ("human", prompt)]
    if mode == "json":
        descriptions = str(DESCRIPTIONS) + ". Use name=none and record_id=null when no tool applies."
        msg, metrics = measured(model().bind(format=Selection.model_json_schema()), [("system", SYSTEM + descriptions), ("human", prompt)])
        choice = Selection.model_validate_json(msg.content)
    else:
        msg, metrics = measured(model().bind_tools(TOOLS), messages)
        if msg.invalid_tool_calls or len(msg.tool_calls) > 1:
            raise ValueError("Ambiguous tool selection")
        if msg.tool_calls:
            c = msg.tool_calls[0]
            args = RecordArgs.model_validate(c["args"])
            choice = Selection(name=c["name"], record_id=args.record_id)
        else:
            choice = Selection(name="none", record_id=None)
    if choice.name != "none":
        RecordArgs(record_id=choice.record_id)
    elif choice.record_id is not None:
        raise ValueError("Unexpected record ID")
    return choice, metrics


def diagnose(proof):
    prompt = ("Classify this evidence. difference_cents is expected minus billed, or null if unknown. "
              "Use insufficient for missing expected, balanced for zero difference, discrepancy otherwise. " + str(proof))
    msg, metrics = measured(model().bind(format=Diagnosis.model_json_schema()), prompt)
    return Diagnosis.model_validate_json(msg.content), metrics
