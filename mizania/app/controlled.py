"""One controlled script over genuine MCP, isolated from operational stores."""
import json
import shutil

from mizania.agents.contracts import EvaluationIntake
from mizania.agents.provider import ProviderSettings, Reply


class DemonstrationProvider:
    settings = ProviderSettings(provider="controlled", model="phase4-scripted", endpoint="local-fixture")

    def __init__(self, events, completed=0):
        first, second = events

        def claims(second_family):
            return {"evidence":"C", "claims":[{"event":first,"families":["missing"]},
                                              {"event":second,"families":[second_family]}]}

        script = [{"action":"reconcile"}, "inspect_schema", "reconcile_chain", claims("quota"),
                  {"action":"cause"}, "inspect_logs", claims("tariff"), "simulate_repair",
                  {"action":"both","evidence":"S"}, {"verdict":"accept","evidence":"S"}]
        self.script = iter(script[completed:])

    def decide(self, prompt, *, timeout, max_tokens, schema, tools):
        step = next(self.script,None)
        if step is None:
            raise RuntimeError("Controlled decisions exhausted")
        if isinstance(step, str):
            if schema or step not in {spec["function"]["name"] for spec in tools}:
                raise ValueError("Controlled tool is not available in this state")
            return Reply("", [{"name":step,"args":{}}], [], {})
        if not schema:
            raise ValueError("Controlled JSON decision requires a structured schema")
        return Reply(json.dumps(step), [], [], {})


def setup(root, data):
    fixture = root/"demo-fixture"
    data.mkdir(parents=True, exist_ok=True)
    target = data/"operations.sqlite"
    if not target.exists():
        scratch = target.with_suffix(".tmp")
        shutil.copyfile(fixture/"operations.sqlite", scratch)
        scratch.replace(target)
    return EvaluationIntake.model_validate_json((fixture/"request.json").read_text())
