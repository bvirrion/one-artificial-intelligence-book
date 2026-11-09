"""Design B beside design A, measured: the same engines and trace, every turn of a session
sent to router session mod 2. One run of each, A first: the comparison anyone runs first."""
import json
import runpy
from pathlib import Path

import numpy as np
from lab.engine_ctl import ENGINE, Engine
from lab.loadgen import replay

Q, T = runpy.run_path("steps/s01_question.py"), runpy.run_path("steps/s02_trace.py")
PORTS = {"A": (30260, 30262), "B": (30264, 30266)}  # workers; each router on the next port
SAVE = Path("../../../.lab-cache/inference/26")


def run(design, trace=T["TRACE"], where=None, source=ENGINE):
    """One run of a design on fresh engines: the records and each worker's counters."""
    where, (p0, p1) = where or T["assign"](trace)[design], PORTS[design]
    with Engine(port=p0, source=source) as e0, Engine(port=p1, source=source) as e1:
        records = replay(trace, "127.0.0.1", lambda i: (e0, e1)[where[i]].router_port)
        return records, [e0.stats(), e1.stats()]


def summary(records, stats, seconds=T["SECONDS"]):
    """The numbers every comparison reads, from one run."""
    ttft = [r.first - r.arrival for r in records if r.times]
    gaps = np.concatenate([np.diff(r.times) for r in records if len(r.times) > 1])
    return {"goodput": Q["goodput"](records, seconds),
            "refused": sum(bool(getattr(r, "refused", None)) for r in records),
            "ttft50": float(np.median(ttft)), "ttft99": float(np.percentile(ttft, 99)),
            "itl50": float(np.percentile(gaps, 50)), "hits": sum(s["hits"] for s in stats),
            "compute": sum(s["seconds"] for s in stats),
            "tokens": sum(len(r.times) for r in records),
            "good_tokens": sum(len(r.times) for r in records if Q["good"](r))}


def show(name, s):
    print(f"{name:9} goodput {s['goodput']:.2f}/s, refused {s['refused']:2}, TTFT p50 "
          f"{1000 * s['ttft50']:3.0f} p99 {1000 * s['ttft99']:4.0f} ms, ITL p50 "
          f"{1000 * s['itl50']:.2f} ms, hits {s['hits']:4.0f}, compute {s['compute']:4.1f} s")


def save(step, data):
    SAVE.mkdir(parents=True, exist_ok=True)
    (SAVE / f"{step}.json").write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    first = {d: summary(*run(d)) for d in ("A", "B")}  # one run each, A then B
    for d, s in first.items():
        show(f"design {d}", s)
    a, b = first["A"], first["B"]
    print(f"B against A: goodput {b['goodput'] / a['goodput'] - 1:+.1%}, TTFT p99 "
          f"{b['ttft99'] / a['ttft99'] - 1:+.0%}, "
          f"compute {b['compute'] / a['compute'] - 1:+.0%}")
