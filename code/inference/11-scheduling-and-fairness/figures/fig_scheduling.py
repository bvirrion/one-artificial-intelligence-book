"""Data for chapter 11's charts, all from the simulator with ch. 9's fixed cost, so exact: B's TTFT p90 against A's
request rate for each policy (isolation.csv); A's share of the weighted service second by second under first come,
round robin and VTC (share.csv); and, on s01's trace, the 99th percentile gap between tokens and the TTFT p90 against
the prefill chunk (chunk.csv). The policies are step s04's own classes, read from its file. Run by tools/figdata.sh."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
src = (HERE / "steps" / "s04_vtc.py").read_text(encoding="utf8")
ns: dict = {}
exec(src[:src.index("for rate_b in")], ns)  # the step's imports, cost, trace builder and policies; nothing printed
simulate, Continuous, RoundRobin, VTC, two_tenants = (ns[k] for k in ("simulate", "Continuous", "RoundRobin", "VTC",
                                                                      "two_tenants"))
COST, W_IN, W_OUT = ns["COST"], ns["W_IN"], ns["W_OUT"]
POLICIES = {"fcfs": Continuous, "rr": RoundRobin, "vtc": VTC}


def ttft90(records, tenant):
    return 1000 * np.percentile([r.first - r.arrival for r in records if r.tenant == tenant], 90)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["rate_a,fcfs,rr,vtc"]
    for rate_a in range(5, 101, 5):
        trace = two_tenants(rate_a, 20)
        rows.append(f"{rate_a}," + ",".join(f"{ttft90(simulate(trace, p(), COST, 8), 1):.1f}"
                                            for p in POLICIES.values()))
    (OUT / "isolation.csv").write_text("\n".join(rows) + "\n", encoding="utf8")

    trace, rows = two_tenants(60, 100), ["second,fcfs,rr,vtc"]
    shares = {}
    for name, p in POLICIES.items():
        records, got = simulate(trace, p(), COST, 8), np.zeros((2, 24))
        for r in records:
            if r.start < 24:
                got[r.tenant, int(r.start)] += W_IN * r.prompt
            for t in r.times:
                if t < 24:
                    got[r.tenant, int(t)] += W_OUT
        shares[name] = got[0] / got.sum(axis=0)
    rows += [f"{s + 0.5}," + ",".join(f"{shares[n][s]:.3f}" for n in POLICIES) for s in range(24)]
    (OUT / "share.csv").write_text("\n".join(rows) + "\n", encoding="utf8")

    trace, rows = two_tenants(60, 20), ["chunk,itl99,ttft90_a,ttft90_b"]
    for chunk in (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256):
        records = simulate(trace, Continuous(), COST, 8, chunk=chunk)
        itl = 1000 * np.percentile(np.concatenate([np.diff(r.times) for r in records if len(r.times) > 1]), 99)
        rows.append(f"{chunk},{itl:.2f},{ttft90(records, 0):.1f},{ttft90(records, 1):.1f}")
    (OUT / "chunk.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
