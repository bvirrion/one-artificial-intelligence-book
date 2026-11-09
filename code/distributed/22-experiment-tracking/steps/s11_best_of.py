"""A new file: twenty runs of one config that differ only in their seed. Each is scored on 32 windows of the
selection half of the validation text, the number a sweep looks at, and on 256 windows of the other half, kept for
the report. The winner by the first number is reported by the second."""
import statistics

import torch
from lab.trainer import evaluate
from tiny import DEFAULT, report_data, select_data, train

SEEDS = range(1, 21)


def final(seed):
    model, _, _ = train({**DEFAULT, "seed": seed})
    with torch.no_grad():
        select = evaluate(model, select_data, DEFAULT["block"], n=32)[0]
        return select, evaluate(model, report_data, DEFAULT["block"])[0]


def results():
    return {seed: final(seed) for seed in SEEDS}


if __name__ == "__main__":
    runs = results()
    for seed, (select, report) in runs.items():
        print(f"seed {seed:2}: selection {select:.4f}  report {report:.4f}")
    best = min(runs, key=lambda s: runs[s][0])
    gap = statistics.mean(r - s for s, r in runs.values())  # the two halves differ for every run alike
    print(f"the winner, seed {best}: selection {runs[best][0]:.4f}, report {runs[best][1]:.4f}")
    print(f"mean of the twenty: selection {statistics.mean(s for s, _ in runs.values()):.4f},"
          f" report {statistics.mean(r for _, r in runs.values()):.4f}")
    print(f"the winner's selection number is optimistic by {runs[best][1] - runs[best][0] - gap:+.4f}")
    rank = sorted(runs, key=lambda s: runs[s][1]).index(best) + 1
    print(f"on the report windows the winner ranks {rank} of 20; the best there is seed"
          f" {min(runs, key=lambda s: runs[s][1])}")
