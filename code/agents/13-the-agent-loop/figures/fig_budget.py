"""Figures: the share of 200 town questions answered right, and the input tokens spent a question,
against the step budget (budget.csv); the mean input tokens of each step of a run (tokens.csv),
for the stand-in with slip 0.3. Writes figdata/agents/13-the-agent-loop/."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.agent import run_agent  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402
from library import Library, tasks  # noqa: E402
from standin import StandIn  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
runs = [(t, run_agent(StandIn(slip=0.3), ToolRegistry(Library().tools()), t.text, max_steps=40))
        for t in tasks(200, seed=1)]
rows = [["budget", "right", "tokens"]]
for b in range(1, 31):  # a budget of b steps: the runs that answered within b, the tokens of b
    right = sum(tr.final == t.answer and len(tr.steps) <= b for t, tr in runs)
    tokens = sum(sum(s.input_tokens for s in tr.steps[:b]) for _, tr in runs)
    rows.append([b, f"{right / len(runs):.3f}", f"{tokens / len(runs):.0f}"])
with open(OUT / "budget.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
per = {}
for _, tr in runs:
    for s in tr.steps:
        per.setdefault(s.index + 1, []).append(s.input_tokens)
with open(OUT / "tokens.csv", "w", newline="") as f:
    csv.writer(f).writerows([["step", "runs", "tokens"]] + [
        [k, len(v), f"{sum(v) / len(v):.1f}"] for k, v in sorted(per.items()) if len(v) >= 10])
