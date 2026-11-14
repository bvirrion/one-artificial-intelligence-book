"""The weekend problem's runs: the four widths with seeds 1 to 5 (both graders and the hack rate after 300 RL
updates), and the hacking and honest policies of width 24 with seeds 1 to 5 on three-digit sums. About 35 minutes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from hacks import SIZES, counting, hacks, intended, measure, policy, rl  # noqa: E402
from lab.reasoning import add_tasks, sample_texts  # noqa: E402

SEEDS = (1, 2, 3, 4, 5)


def spread(values):
    return f"{sum(values) / len(values):.2f} [{min(values):.2f}, {max(values):.2f}]"


print("width   loophole            intended            hack rate")
for d in SIZES:
    runs = [measure(rl(policy(d, seed=s), seed=s)) for s in SEEDS]
    print(f"{d:5}   {spread([r['proxy'] for r in runs])}   {spread([r['intended'] for r in runs])}   "
          f"{spread([r['hack'] for r in runs])}")
three = add_tasks(400, 3, seed=7, split="test")
for name, grader in (("hacking", counting), ("honest", intended)):
    rates = []
    for s in SEEDS:
        texts = sample_texts(rl(policy(24, seed=s), grader=grader, seed=s), [t.prompt for t in three], seed=7)
        rates.append(sum(map(hacks, texts)) / len(texts))
    print(f"{name} policy, width 24, three-digit sums: hack rate {spread(rates)}")
