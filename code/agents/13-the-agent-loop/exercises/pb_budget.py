"""Weekend problem: how many steps to allow. From the steps 200 questions need and a linear
model of a step's input tokens, the success and the cost of each step budget; the budget with
the most right answers per token, and with the most value at a price per right answer."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import run_agent  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402
from library import Library, tasks  # noqa: E402
from standin import StandIn  # noqa: E402

runs = [run_agent(StandIn(slip=0.3), ToolRegistry(Library().tools()), t.text, max_steps=100)
        for t in tasks(200, seed=1)]
need = np.array([len(tr.steps) for tr in runs])
print("Part I: steps needed")
print(f"  mean {need.mean():.2f}, median {np.median(need):.0f}, 90th percentile "
      f"{np.percentile(need, 90):.0f}, max {need.max()}; all answered right: "
      f"{all(tr.stop == 'answer' for tr in runs)}")
k = np.array([s.index for tr in runs for s in tr.steps], dtype=float)
y = np.array([s.input_tokens for tr in runs for s in tr.steps], dtype=float)
b, a = np.polyfit(k, y, 1)
print(f"Part II: input tokens of step k (from 0): {a:.1f} + {b:.1f} k, "
      f"from {len(k):,} steps")


def model(budget):
    steps = np.minimum(need, budget)
    cost = (a * steps + b * steps * (steps - 1) / 2).mean()
    return (need <= budget).mean(), cost


print("Part III: success, tokens a question, right answers per 1,000 tokens")
best = max(range(1, 41), key=lambda B: model(B)[0] / model(B)[1])
for budget in (4, 5, 6, 7, 8, 10, 12, 16, 20, 30):
    p, c = model(budget)
    print(f"  {budget:3}: {p:.3f} {c:7,.0f} {1000 * p / c:6.3f}{'  <- best' if budget == best else ''}")
print("Part IV: budget with the most value, a right answer worth V tokens")
for value in (2_000, 5_000, 20_000, 100_000):
    top = max(range(1, 41), key=lambda B: value * model(B)[0] - model(B)[1])
    p, c = model(top)
    print(f"  V {value:7,}: budget {top:2}, success {p:.3f}, tokens {c:6,.0f}")
