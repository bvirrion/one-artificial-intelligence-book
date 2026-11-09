"""Data for chapter 14's exact charts, from the fleet simulator with chapter 13's public constants: the p99 time to the
first token against the fleet's load for four routers; against the age of the loads a router reads, at 130 requests a
second; and the hit rate against the p99 for cache-aware routing under load bounds from tight to none. Run by
tools/figdata.sh; exact, so the CSVs are the same on every run. About three minutes."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name


def routers():
    """s09's definitions, without its tables."""
    src = (HERE / "steps" / "s09_consistent_hash.py").read_text(encoding="utf8")
    ns: dict = {}
    exec(src[:src.index("\nd = describe(TRACE)")], ns)
    return ns


def p99(records):
    import numpy as np
    return float(np.percentile([r.first - r.arrival for r in records], 99))


def main():
    from lab.servesim import fleet
    from lab.trace import poisson_trace
    OUT.mkdir(parents=True, exist_ok=True)
    ns = routers()

    def run(router, rate):
        trace = poisson_trace(rate, 60, "chat", "chat", seed=1)
        return p99(fleet(trace, router, ns["GPU"], ns["WORKERS"], ns["SLOTS"]))

    makers = [ns["RoundRobin"], ns["LeastLoaded"], lambda: ns["LeastLoaded"](0.5), lambda: ns["TwoChoices"](0.5)]
    rows = [f"{rate}," + ",".join(f"{run(make(), rate):.4f}" for make in makers) + "\n"
            for rate in (60, 80, 100, 110, 120, 130, 135, 140, 145)]
    (OUT / "load.csv").write_text("rate,roundrobin,leastloaded,stale,twochoices\n" + "".join(rows))
    rr = run(ns["RoundRobin"](), 130)
    rows = [f"{age},{run(ns['LeastLoaded'](age), 130):.4f},{run(ns['TwoChoices'](age), 130):.4f},{rr:.4f}\n"
            for age in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)]
    (OUT / "staleness.csv").write_text("age,leastloaded,twochoices,roundrobin\n" + "".join(rows))
    rows = []
    for slack in (1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0):
        records = ns["run"](ns["Bounded"](slack))
        hit = sum(r.cached for r in records) / sum(r.prompt for r in records)
        rows.append(f"{slack},{hit:.4f},{p99(records):.4f}\n")
    (OUT / "bound.csv").write_text("slack,hit,p99\n" + "".join(rows))
    rows = []
    for name, make in (("no bound", ns["CacheAware"]), ("round robin", ns["RoundRobin"])):
        records = ns["run"](make())
        hit = sum(r.cached for r in records) / sum(r.prompt for r in records)
        rows.append(f"{name},{hit:.4f},{p99(records):.4f}\n")
    (OUT / "bound_ends.csv").write_text("router,hit,p99\n" + "".join(rows))


if __name__ == "__main__":
    main()
