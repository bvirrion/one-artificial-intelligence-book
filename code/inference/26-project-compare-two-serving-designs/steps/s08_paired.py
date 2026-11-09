"""Paired replay: six pairs of fresh runs on one trace, the order alternating, and a bootstrap
over the pairs for B against A, beside A against A and the effect of the order itself."""
import json
import runpy

import numpy as np

S, N = runpy.run_path("steps/s05_same_ports.py"), runpy.run_path("steps/s07_a_vs_a.py")
D, Q = S["D"], S["D"]["Q"]


def interval(values, level=Q["LEVEL"], draws=10_000, seed=26):
    """The mean and a percentile bootstrap interval for it, resampling whole pairs."""
    v, rng = np.asarray(values), np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (draws, len(v)))].mean(axis=1)
    return v.mean(), *np.percentile(means, [50 * (1 - level), 50 * (1 + level)])


def paired(runs, pairs):
    """Pairs of the two runs, a then b, then b then a; each run gives a summary."""
    a, b = runs
    return [{d: runs[d]() for d in ((a, b) if k % 2 == 0 else (b, a))} for k in range(pairs)]


def verdict(diffs, floor):
    """Shown: the interval excludes zero and the mean is past A against A's floor."""
    mean, lo, hi = interval(diffs)
    shown = (lo > 0 or hi < 0) and abs(mean) > floor
    says = ("higher" if mean > 0 else "lower") if shown else "no difference shown"
    return mean, lo, hi, says


def table(pairs, a, b, floors):
    for m in N["METRICS"]:
        mean, lo, hi, says = verdict([p[b][m] / p[a][m] - 1 for p in pairs], floors[m])
        print(f"  {m:8} {mean:+6.1%} [{lo:+6.1%}, {hi:+6.1%}]  floor {floors[m]:5.1%}  "
              f"{b} {says}")


if __name__ == "__main__":
    noise = json.loads((D["SAVE"] / "s07_a_vs_a.json").read_text())
    floors = {m: max(abs(d[m]) for d in map(N["relative"], noise)) for m in N["METRICS"]}
    pairs = paired({d: lambda d=d: D["summary"](*S["run"](d)) for d in "AB"}, Q["PAIRS"])
    for k, p in enumerate(pairs):
        print(f"pair {k + 1}, {''.join(p)}: goodput "
              + "  ".join(f"{d} {p[d]['goodput']:.2f}" for d in "AB"))
    print(f"B against A, mean of {len(pairs)} pairs, {Q['LEVEL']:.0%} bootstrap interval:")
    table(pairs, "A", "B", floors)
    first, second = ([list(p.values())[k]["goodput"] for p in pairs] for k in (0, 1))
    mean, lo, hi = interval([s / f - 1 for f, s in zip(first, second, strict=True)])
    print(f"second run against first, either design: goodput {mean:+.1%} "
          f"[{lo:+.1%}, {hi:+.1%}]")
    D["save"]("s08_paired", [{"order": "".join(p), **p} for p in pairs])
