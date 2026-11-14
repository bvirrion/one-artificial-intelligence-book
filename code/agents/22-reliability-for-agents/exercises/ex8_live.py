"""Exercise 8: a run recorded, then replayed three ways: against the live service with no keys,
against it with keys, and with the tools' recorded results in place of the tools."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from billing import invoices, tools  # noqa: E402
from billmodel import biller_model  # noqa: E402
from lab.agent import run_agent  # noqa: E402
from lab.llm import ModelPolicy, Recorder, ReplayBackend  # noqa: E402
from lab.tools import Tool, ToolRegistry  # noqa: E402
from services import Service  # noqa: E402

TODO = invoices(5)


def key(kind, inv, attempt):
    return f"run-7:{kind}:{inv}"


def recorded(registry, messages):
    """The registry's tools, each answering with the results the run recorded, in order."""
    results = [m["content"] for m in messages if m["role"] == "tool_result"]
    return ToolRegistry([Tool(t.name, t.description, t.schema, lambda args: results.pop(0))
                         for t in registry.tools])


for way in ("live, no keys", "live, keys", "recorded results"):
    live = Service(keys=way != "live, no keys")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "run.jsonl"
        run = run_agent(ModelPolicy(Recorder(biller_model(TODO), path), max_tokens=64),
                        tools(live, key), "Bill.")
        sent = live.n
        reg = recorded(tools(live, key), run.messages) if way == "recorded results" \
            else tools(live, key)
        again = run_agent(ModelPolicy(ReplayBackend(path), max_tokens=64), reg, "Bill.")
    print(f"{way:16}: same messages {again.messages == run.messages}; the replay sent"
          f" {live.n - sent:2} requests; {live.duplicates():2} effects repeated")
