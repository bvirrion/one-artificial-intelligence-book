"""Exercise 6: the same twenty runs, the winner chosen on 8, 32, 128 or 512 windows of the selection half. How does
the winner's optimism change, and does the choice of winner?"""
import statistics
import sys
from pathlib import Path

import torch
from lab.trainer import evaluate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s11_best_of import SEEDS  # noqa: E402
from tiny import DEFAULT, report_data, select_data, train  # noqa: E402

models = {seed: train({**DEFAULT, "seed": seed})[0] for seed in SEEDS}
with torch.no_grad():
    report = {seed: evaluate(m, report_data, DEFAULT["block"])[0] for seed, m in models.items()}
    for n in (8, 32, 128, 512):
        select = {seed: evaluate(m, select_data, DEFAULT["block"], n=n)[0] for seed, m in models.items()}
        gap = statistics.mean(report[s] - select[s] for s in SEEDS)
        best = min(SEEDS, key=select.get)
        rank = sorted(SEEDS, key=report.get).index(best) + 1
        print(f"{n:3} windows: winner seed {best:2} (rank {rank:2} on the report windows),"
              f" optimistic by {report[best] - select[best] - gap:+.4f}")
