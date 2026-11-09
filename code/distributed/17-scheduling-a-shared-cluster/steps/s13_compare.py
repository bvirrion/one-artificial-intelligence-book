"""A new file: on the same 20 seeded workloads and nodes of 8, the full policy, then with each mechanism removed."""
from dataclasses import replace
from functools import partial
from statistics import mean, stdev

from lab.schedsim import backfill, fifo, priority, simulate, workload

SLOTS, NODE, SEEDS, C, EVERY = 64, 8, range(20), 0.05, 1.0


def jobs_of(seed):
    return [replace(j, priority=int(j.team == "prod"), every=EVERY, save=C, useful=1 - C / EVERY)
            for j in workload(seed=seed, n=2000, slots=SLOTS, load=0.9, teams=("prod", "res", "res", "res"))]


FULL = dict(order=backfill, fit="best", preempt=True, grace=0.1)
CONFIGS = {"full": {}, "no backfill": dict(order=fifo), "spread, not best": dict(fit="spread"),
           "no preemption": dict(preempt=False), "no save on stop": dict(grace=0.0)}


def metrics(jobs, order, fit, preempt, grace):
    r = simulate(jobs, SLOTS, partial(priority, then=order), node=NODE, fit=fit, preempt=preempt, grace=grace)
    def wait(test):
        return mean(r.wait(j) for j in jobs if test(j))
    return (100 * r.utilisation, wait(lambda j: j.team == "prod"), wait(lambda j: j.team == "res"),
            wait(lambda j: j.size >= 16))


runs = {name: [] for name in CONFIGS}
for seed in SEEDS:
    jobs = jobs_of(seed)  # common random numbers: every configuration sees the same jobs
    for name, change in CONFIGS.items():
        runs[name].append(metrics(jobs, **{**FULL, **change}))
print(f"{'':<17}{'useful %':>9}{'prod h':>9}{'res h':>9}{'16-32 h':>9}   against full, paired: mean +- s.e.")
for name, rows in runs.items():
    means = [mean(col) for col in zip(*rows, strict=True)]
    diffs = [[a[i] - b[i] for a, b in zip(rows, runs["full"], strict=True)] for i in (0, 3)]
    se = [stdev(d) / len(d) ** 0.5 for d in diffs]
    paired = f"   useful {mean(diffs[0]):+5.1f} +- {se[0]:.1f}, 16-32 {mean(diffs[1]):+6.1f} +- {se[1]:.1f} h"
    print(f"{name:<17}" + "".join(f"{m:>9.1f}" for m in means) + ("" if name == "full" else paired))
