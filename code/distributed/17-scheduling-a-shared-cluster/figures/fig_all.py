"""Write the chart data: the wait CDF by policy (the jobs of s03-s04), the allocation rate against useful
utilisation (the runs of s08, s09 and s11), and backfill against the error of the time limits (5 seeds)."""
import random
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import mean

from lab.schedsim import backfill, fifo, greedy, priority, simulate, workload

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name
SLOTS = 64


def cdf():
    jobs = workload(seed=0, n=3000, slots=SLOTS, load=0.9)
    waits = {}
    for name, policy in (("fifo", fifo), ("greedy", greedy), ("backfill", backfill)):
        result = simulate(jobs, SLOTS, policy)
        waits[name] = [result.wait(j) for j in jobs]
    rows = ["hours,fifo,greedy,backfill"]
    for i in range(41):  # 0.1 h to 1000 h, ten points a decade
        h = 0.1 * 10 ** (i / 10)
        rows.append(f"{h:.4g}," + ",".join(f"{sum(w <= h for w in ws) / len(ws):.4f}" for ws in waits.values()))
    return rows


def allocation():
    base = [replace(j, priority=int(j.team == "prod")) for j in workload(
        seed=0, n=3000, slots=SLOTS, load=0.9, teams=("prod", "res", "res", "res"))]
    policy, tau, c = partial(priority, then=backfill), 1.08, 0.05  # tau: s09's Young interval
    saving = [replace(j, every=tau, save=c, useful=1 - c / tau) if j.team == "res" else j for j in base]
    rng, busy = random.Random(2), []
    for j in workload(seed=0, n=3000, slots=SLOTS, load=0.95, teams=("prod", "res", "res", "res")):
        if j.size <= 8 and rng.random() < 0.15:
            busy.append(replace(j, team="notebook", useful=0.1))
        else:
            busy.append(replace(j, priority=int(j.team == "prod"), useful=1 - rng.uniform(0.0, 0.3)))
    runs = [("no stops", simulate(base, SLOTS, policy)),
            ("no saves", simulate(base, SLOTS, policy, preempt=True)),
            ("every tau", simulate(saving, SLOTS, policy, preempt=True)),
            ("and on stop", simulate(saving, SLOTS, policy, preempt=True, grace=0.1)),
            ("busy week", simulate(busy, SLOTS, policy, preempt=True))]
    return ["x,name,allocated,useful"] + [f"{i},{name},{r.allocation_rate:.4f},{r.utilisation:.4f}"
                                         for i, (name, r) in enumerate(runs)]


def estimates():
    rows = ["factor,mean,large,fifo"]
    seeds = [workload(seed=s, n=2000, slots=SLOTS, load=0.9) for s in range(5)]
    base = mean(mean(r.wait(j) for j in jobs) for jobs in seeds for r in [simulate(jobs, SLOTS, fifo)])
    for f in (1, 1.5, 2, 3, 4, 6, 8, 12, 16):
        m, big = [], []
        for jobs in seeds:
            asked = [replace(j, requested=f * j.runtime) for j in jobs]
            r = simulate(asked, SLOTS, backfill)
            m.append(mean(r.wait(j) for j in asked))
            big.append(mean(r.wait(j) for j in asked if j.size >= 16))
        rows.append(f"{f},{mean(m):.3f},{mean(big):.3f},{base:.3f}")
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("cdf", cdf()), ("allocation", allocation()), ("estimates", estimates())):
        (OUT / f"{name}.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
