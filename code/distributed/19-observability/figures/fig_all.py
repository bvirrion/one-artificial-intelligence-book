"""Write the chart data: the mean, median, p99 and max of 1,000 simulated workers over 100 steps, one of them slow from
step 50 (s06's emitter); the spans of four real ranks over three steps (laptop); and the chance of keeping a trace of
a worker slow on one step in a hundred within an hour, against the sampling rate (s13's formula)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
from ranks import run  # noqa: E402

PHASES = ("data", "forward", "backward", "all-reduce", "optimiser")


def emitter():
    rng = np.random.default_rng(0)
    rows = ["step,mean,median,p99,max"]
    for step in range(100):
        t = rng.normal(210, 30, 1000).clip(150)
        if step >= 50:
            t[617] = 900 + rng.normal(0, 10)
        rows.append(f"{step},{t.mean():.2f},{np.median(t):.2f},{np.percentile(t, 99):.2f},{t.max():.2f}")
    return rows


def timeline():
    """One file per phase: a span is two points, its start and its end at the rank's height, then a gap."""
    spans = run(29940, steps=103, finish=lambda rank, group, tracer: [e for e in tracer.events
                                                                      if e["args"]["step"] >= 100])
    zero = min(e["ts"] for events in spans.values() for e in events)
    files = {}
    for phase in PHASES:
        rows = ["ms,rank"]
        for rank, events in sorted(spans.items()):
            for e in events:
                if e["name"] == phase:
                    start, end = (e["ts"] - zero) / 1000, (e["ts"] + e["dur"] - zero) / 1000
                    rows += [f"{start:.3f},{rank}", f"{end:.3f},{rank}", "nan,nan"]
        files[f"timeline_{phase.replace('-', '')}"] = rows
    return files


def sampling():
    rows = ["n,chance"]
    for i in range(41):  # 1 in 10 to 1 in 1,000,000
        n = 10 ** (1 + i / 8)
        rows.append(f"{n:.1f},{1 - (1 - 0.01 / n) ** round(3600 / 0.21):.5f}")
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    files = {"emitter": emitter(), "sampling": sampling(), **timeline()}
    for name, rows in files.items():
        (OUT / f"{name}.csv").write_text("\n".join(rows) + "\n")
        print("wrote", name)
