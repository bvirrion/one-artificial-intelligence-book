"""To save the restarts: both designs on one pair of engines, A then B and then, on a new
pair, B then A. The second run of each pair inherits what the first left in the caches."""
import runpy

from lab.engine_ctl import Engine
from lab.loadgen import replay

S = runpy.run_path("steps/s05_same_ports.py")
D, TRACE = S["D"], S["D"]["T"]["TRACE"]
WHERE = D["T"]["assign"](TRACE)


def back_to_back(order):
    """Each design of order in turn on the same two engines, never restarted."""
    with Engine(port=D["PORTS"]["A"][0]) as e0, Engine(port=D["PORTS"]["A"][1]) as e1:
        out = {}
        for design in order:
            before = [e0.stats(), e1.stats()]
            w = WHERE[design]
            records = replay(TRACE, "127.0.0.1", lambda i, w=w: (e0, e1)[w[i]].router_port)
            counts = zip([e0.stats(), e1.stats()], before, strict=True)
            out[design] = D["summary"](records, [{k: a[k] - b[k] for k in ("hits", "seconds")}
                                                 for a, b in counts])
        return out


for order in ("AB", "BA"):
    got = back_to_back(order)
    for design in order:
        D["show"](f"{design}, {'first' if design == order[0] else 'second'}", got[design])
    print(f"  B against A: goodput {got['B']['goodput'] / got['A']['goodput'] - 1:+.1%}, "
          f"TTFT p50 {got['B']['ttft50'] / got['A']['ttft50'] - 1:+.0%}")
