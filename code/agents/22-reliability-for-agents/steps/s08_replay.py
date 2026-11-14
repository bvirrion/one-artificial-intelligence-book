import tempfile
from pathlib import Path

from billing import invoices, tools
from billmodel import biller_model
from lab.agent import run_agent
from lab.llm import ModelPolicy, Recorder, ReplayBackend
from services import Service

TODO, calls = invoices(5), []


def key(kind, inv, attempt):
    return f"run-7:{kind}:{inv}"


with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "run.jsonl"
    first = Service(lose={4})  # a lost reply, so the run has a retry in it
    model = Recorder(biller_model(TODO, calls), path)
    run = run_agent(ModelPolicy(model, max_tokens=64), tools(first, key), "Bill.")
    print(f"the run: {len(run.steps)} steps, the model called {len(calls)} times,",
          f"{len(path.read_text().splitlines())} responses recorded")
    calls.clear()
    second = Service(lose={4})  # a fresh STAND-IN service, never the live one
    again = run_agent(ModelPolicy(ReplayBackend(path), max_tokens=64), tools(second, key),
                      "Bill.")
print(f"the replay: {len(again.steps)} steps, the model called {len(calls)} times")
print("same messages:", again.messages == run.messages, "| same calls:",
      again.calls() == run.calls(), "| same effects:", second.effects == first.effects)
