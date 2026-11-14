import tempfile
import time
from pathlib import Path

from billing import invoices, tools
from billmodel import biller_model
from lab.agent import run_agent
from lab.llm import ModelPolicy, Recorder, ReplayBackend, SimClock
from services import Service

TODO = invoices(5)


def key(kind, inv, attempt):
    return f"run-7:{kind}:{inv}"


def record_and_replay(stamp):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "run.jsonl"
        model = Recorder(biller_model(TODO), path)
        run = run_agent(ModelPolicy(model, max_tokens=64),
                        tools(Service(), key, stamp=stamp()), "Bill.")
        again = run_agent(ModelPolicy(ReplayBackend(path), max_tokens=64),
                          tools(Service(), key, stamp=stamp()), "Bill.")
    why = f" ({again.error.split(':')[0]})" if again.error else ""
    print(f"  the run: {len(run.steps)} steps, {run.stop}; the replay: {len(again.steps)}"
          f" steps, {again.stop}{why}")
    return run


print("the mail tool stamps its reply with the time it reads from the system:")
record_and_replay(lambda: time.time)
print("the clock injected, the replay given the run's start:")
run = record_and_replay(lambda: SimClock(start=1_794_700_800.0).now)
print("  reply:", run.messages[4]["content"])
