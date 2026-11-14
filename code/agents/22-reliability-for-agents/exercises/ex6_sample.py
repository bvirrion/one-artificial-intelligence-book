"""Exercise 6: 200 traced runs of 100 invoices, replies lost 1 in 500. Keep one trace in ten,
chosen when the run starts; or keep, at its end, every trace with a step over 5 seconds."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from billing import Biller, invoices, tools  # noqa: E402
from lab.agent import run_agent  # noqa: E402
from lab.llm import SimClock  # noqa: E402
from services import Service  # noqa: E402
from tracing import Tracer  # noqa: E402

slow_runs, slow_steps, head, tail, spans = 0, 0, [0, 0], [0, 0], 0
for seed in range(200):
    clock = SimClock()
    tracer = Tracer(clock)
    reg = tools(Service(p_lost=0.002, seed=seed, clock=clock),
                key=lambda kind, inv, a: f"run-{seed}:{kind}:{inv}")
    for t in reg.tools:
        tracer.tool(t)
    run_agent(tracer.policy(Biller(invoices(100, seed)), lambda m: 0.5 + 0.004 * len(m)), reg,
              "Bill.", max_steps=300)
    slow = sum(s["end"] - s["start"] > 5 for s in tracer.steps())
    slow_runs, slow_steps, spans = slow_runs + (slow > 0), slow_steps + slow, len(tracer.spans)
    if seed % 10 == 0:  # head sampling: decided before anything happened
        head = [head[0] + 1, head[1] + slow]
    if slow:  # tail sampling: decided at the end, on what happened
        tail = [tail[0] + 1, tail[1] + slow]
print(f"200 runs, {spans} spans each; {slow_runs} runs have a step over 5 s, {slow_steps} such steps")
print(f"one in ten, chosen at the start: {head[0]} traces kept, {head[1]} slow steps in them")
print(f"every run with a slow step:     {tail[0]} traces kept, {tail[1]} slow steps in them")
