"""lab.servesim against the laptop: a cost fitted to one engine's steps and prefills, both
designs simulated on the trace, compared with the mean of s08's paired runs."""
import json
import runpy

import numpy as np
from lab.engine_ctl import Engine
from lab.loadgen import replay
from lab.servesim import fit_cost, fleet
from lab.trace import Request

P = runpy.run_path("steps/s08_paired.py")
D, T = P["D"], P["D"]["T"]
MARGIN = 0.25  # written first: the simulator stands in if within 25 % of the measured mean


class Follow:
    """The design's own assignment, as a router of lab.servesim."""

    def __init__(self, trace, where):
        self.where = {id(r): k for r, k in zip(trace, where, strict=True)}

    def route(self, req, workers, now):
        return self.where[id(req)]


def calibrate(port=30268):
    """Decode steps at two batches and two contexts, and prefills at three lengths."""
    steps, prefills = [], []
    with Engine(port=port):
        for batch in (1, 8):
            for context in (64, 1024):
                trace = [Request(0.0, context, 200, session=k) for k in range(batch)]
                gaps = [np.diff(r.times[20:]) for r in replay(trace, "127.0.0.1", port + 1)]
                gap = float(np.median(np.concatenate(gaps)))
                steps.append((batch, batch * (context + 100), gap))  # the whole batch
        for n in (256, 1024, 1792):
            r = replay([Request(0.0, n, 2, session=n)], "127.0.0.1", port + 1)[0]
            prefills.append((n, r.first - r.start))
    return fit_cost(steps, prefills)


if __name__ == "__main__":
    cost = calibrate()
    print(f"fitted: a step {1000 * cost.t_a:.3f} ms + {1000 * cost.t_b:.3f} ms a sequence + "
          f"{1e6 * cost.per_ctx:.4f} us a token of context; "
          f"prefill {1e6 * cost.prefill_per_token:.1f} us a token")
    measured = json.loads((D["SAVE"] / "s08_paired.json").read_text())
    keys = ("goodput", "ttft50", "ttft99", "itl50")
    print(f"{'':17}  goodput  TTFT p50  TTFT p99  ITL p50")
    for design, where in T["assign"](T["TRACE"]).items():
        sim = fleet(T["TRACE"], Follow(T["TRACE"], where), cost, 2, 8, cache_blocks=2048)
        s = D["summary"](sim, [{"hits": 0, "seconds": 0}])
        m = {k: np.mean([p[design][k] for p in measured]) for k in keys}
        for name, row in (("simulated", s), ("measured", m)):
            print(f"{design}, {name:14} {row['goodput']:7.2f} {1000 * row['ttft50']:9.0f} "
                  f"{1000 * row['ttft99']:9.0f} {1000 * row['itl50']:8.2f}")
        off = {k: s[k] / m[k] - 1 for k in keys}
        near = [k for k, v in off.items() if abs(v) <= MARGIN]
        print(f"{design}, off by {'':7} " + " ".join(f"{v:+8.0%}" for v in off.values())
              + f"   within {MARGIN:.0%}: {', '.join(near) or 'none'}")
