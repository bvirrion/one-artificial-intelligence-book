from lab.agent import run_agent
from lab.tools import ToolRegistry
from library import Library, tasks
from standin import StandIn

per_step, totals = {}, []  # input tokens at each step index, over 200 tasks
for task in tasks(200, seed=1):
    tools = ToolRegistry(Library().tools())
    tr = run_agent(StandIn(slip=0.3), tools, task.text, max_steps=40)
    for s in tr.steps:
        per_step.setdefault(s.index + 1, []).append(s.input_tokens)
    totals.append((len(tr.steps), tr.input_tokens))
print(f"{'step':>4} {'runs':>5} {'tokens in, mean':>16}")
for k in (1, 2, 4, 8, 12, 16, 20):
    print(f"{k:4} {len(per_step[k]):5} {sum(per_step[k]) / len(per_step[k]):16.1f}")
for n in (5, 10, 20):
    near = [t for s, t in totals if abs(s - n) <= 1]
    print(f"runs of {n - 1} to {n + 1} steps: {len(near):3}, input tokens in all, mean "
          f"{sum(near) / len(near):7,.0f}")
