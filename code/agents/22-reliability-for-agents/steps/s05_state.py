import json
import tempfile
from pathlib import Path

from billing import Biller, invoices, tools
from lab.agent import run_agent
from runstate import Saving
from services import Service

with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "state.json"
    sizes = []
    policy = Saving(Biller(invoices(3)), path, "run-7")
    tools_ = tools(Service(), key=lambda kind, inv, attempt: f"run-7:{kind}:{inv}")
    run_agent(policy, tools_, "Charge these invoices and mail the receipts.",
              after_result=lambda call, result, tr: sizes.append(path.stat().st_size))
    state = json.loads(path.read_text(encoding="utf8"))
print("saved before each step; bytes after steps 1 to 6:", ", ".join(map(str, sizes)))
print("the last state:")
print("  run", state["run"], "| calls done", state["done"], "of 6 | steps", state["steps"])
print("  random state:", len(state["rng"][1]), "numbers of the Mersenne Twister")
print("  transcript:", len(state["transcript"]), "messages; the last:")
print("   ", state["transcript"][-1]["content"])
