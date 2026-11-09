"""Write the chart data of ch. 29 from the cached bench: the flag table as cells for a heat map, with each probe's
measurement against its threshold, and the time to diagnosis of every one of the 720 orders."""
from itertools import permutations
from pathlib import Path

from lab.fault_bench import FAULTS, PROBES, THRESHOLDS, best_order, expected_time, flag, signatures
from lab.sft import cached

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figdata/post-training/29-diagnosing-post-training-failures"


def write(name, head, rows):
    (OUT / name).write_text(head + "\n" + "\n".join(rows) + "\n", encoding="utf8")


def main():
    table = cached("lab.fault_bench:probe_table", seed=1)
    rows = []
    for y, name in enumerate(FAULTS):
        for x, p in enumerate(PROBES):
            rows.append(f"{x},{y},{int(flag(p, table[name]['probes'][p], THRESHOLDS))}")
    write("heat.csv", "x,y,flag", rows)

    sigs = signatures(table)
    seconds = {p: sum(r["probes"][p]["seconds"] for r in table.values()) / len(table) for p in PROBES}
    named = {"as written": PROBES, "cheapest first": tuple(sorted(PROBES, key=seconds.get)),
             "best": best_order(sigs, seconds), "slowest first": tuple(sorted(PROBES, key=seconds.get))[::-1]}
    rows = []
    for i, (label, order) in enumerate(named.items()):
        t = expected_time(order, sigs, seconds)
        rows.append(f"{i},{label},{t['mean']:.2f},{t['low']:.2f},{t['high']:.2f}")
    write("orders.csv", "i,order,mean,low,high", rows)
    means = sorted(expected_time(o, sigs, seconds)["mean"] for o in permutations(PROBES))
    write("all_orders.csv", "rank,mean", [f"{i + 1},{m:.3f}" for i, m in enumerate(means)])


if __name__ == "__main__":
    main()
