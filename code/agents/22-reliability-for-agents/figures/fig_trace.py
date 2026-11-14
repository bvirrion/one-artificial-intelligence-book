"""The trace of s07 as a timeline: each step's model time and tool time, in simulated seconds,
written to trace.csv. Same run as s07: 100 invoices, replies lost 1 in 100, seed 3."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from billing import Biller, invoices, tools  # noqa: E402
from lab.agent import run_agent  # noqa: E402
from lab.llm import SimClock  # noqa: E402
from services import Service  # noqa: E402
from tracing import Tracer  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name

if __name__ == "__main__":
    clock = SimClock()
    tracer = Tracer(clock)
    registry = tools(Service(p_lost=0.01, seed=3, clock=clock),
                     key=lambda kind, inv, attempt: f"run-7:{kind}:{inv}")
    for t in registry.tools:
        tracer.tool(t)
    run_agent(tracer.policy(Biller(invoices(100)), lambda m: 0.5 + 0.004 * len(m)), registry,
              "Bill.", max_steps=300)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "trace.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "start", "model", "tool"])
        for s in tracer.steps():
            spans = {c["name"].split(":")[0]: c["end"] - c["start"] for c in s["children"]}
            w.writerow([s["step"], round(s["start"], 2), round(spans.get("model", 0), 2),
                        round(spans.get("tool", 0), 2)])
