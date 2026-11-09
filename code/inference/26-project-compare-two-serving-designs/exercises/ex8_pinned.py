"""Exercise 8, measured: A against A again, three pairs, with each worker on a core of its own
and the load generator on a third; the floor beside s07's. About five minutes."""
import json
import os

from common import step
from lab.engine_ctl import Engine
from lab.loadgen import replay

N, S = step("s07_a_vs_a"), step("s05_same_ports")
D, CORES = S["D"], (2, 4, 6)  # one thread of three different cores; the generator on the last
os.sched_setaffinity(0, {CORES[2]})


def pinned_run(trace=D["T"]["TRACE"]):
    where, (p0, p1) = D["T"]["assign"](trace)["A"], D["PORTS"]["A"]
    with Engine(port=p0) as e0, Engine(port=p1) as e1:
        for e, core in ((e0, CORES[0]), (e1, CORES[1])):
            for p in e.procs:  # the worker and its router
                os.sched_setaffinity(p.pid, {core})
        records = replay(trace, "127.0.0.1", lambda i: (e0, e1)[where[i]].router_port)
        return D["summary"](records, [e0.stats(), e1.stats()])


pinned = [[pinned_run() for _ in range(2)] for _ in range(3)]
free = json.loads((D["SAVE"] / "s07_a_vs_a.json").read_text())
for name, pairs in (("not pinned (s07)", free), ("pinned", pinned)):
    diffs = [N["relative"](p) for p in pairs]
    print(f"{name:16} floor: " + ", ".join(f"{m} {max(abs(d[m]) for d in diffs):.1%}"
                                           for m in N["METRICS"]))
