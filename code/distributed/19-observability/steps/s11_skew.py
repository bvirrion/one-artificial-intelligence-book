"""Rank 2's clock is made 20 ms fast. In a ring all-reduce, no rank can finish before every rank has started: check that
rule on every step of the merged trace, with the true clocks and with the skewed one."""
from ranks import run


def finish(rank, group, tracer):
    return {e["args"]["step"]: (e["ts"], e["ts"] + e["dur"]) for e in tracer.events if e["name"] == "all-reduce"}


def violations(spans):
    """Steps where some rank's all-reduce ended before another rank's had begun."""
    steps = spans[0].keys()
    return [s for s in steps if min(spans[r][s][1] for r in spans) < max(spans[r][s][0] for r in spans)]


if __name__ == "__main__":
    for name, skew in (("true clocks", {}), ("rank 2 fast by 20 ms", {2: 0.020})):
        bad = violations(run(29940, steps=200, finish=finish, skew=skew))
        print(f"{name:20} steps in which an all-reduce ends before another begins: {len(bad)} of 200")
