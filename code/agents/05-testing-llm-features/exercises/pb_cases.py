"""Weekend problem: how many cases does a gate need? Every number comes from the stand-in of feature.py through
Book 11's harness, or from a formula printed beside it."""
import math
import random

from _load import S05
from feature import case
from lab.evalstats import items_for_power
from lab.harness import Decoding, Item, Suite
from scipy import stats

Z, ZP, DELTA, MARGIN = stats.norm.ppf(0.975), stats.norm.ppf(0.8), 0.03, S05["MARGIN"]
run, feature, gate = S05["run"], S05["as_model"], S05["gate"]
ITEMS = [Item(f"case-{i:04d}", note, target, {"kind": kind})
         for i, (note, target, kind) in enumerate(map(case, range(1600)))]
BIG = Suite("orders-1600", ITEMS, S05["SUITE"].grader)


def n_for(sd, effect):
    return math.ceil(((Z + ZP) * sd / effect) ** 2)


def sd_of(old, new, suite, k=1, seed=0):
    """The sd of a case's difference new - old (each case's score averaged over k samples)."""
    a = run(suite, feature(old), seeds=(seed,), samples=k).per_item()
    b = run(suite, feature(new), seeds=(100 + seed,), samples=k).per_item()
    d = [b[i] - a[i] for i in a]
    mean = sum(d) / len(d)
    return math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1)), mean


def power_detect(effect, sd, n):
    return stats.norm.cdf(effect * math.sqrt(n) / sd - Z)


def accept_bound(effect, sd, n):
    return stats.norm.cdf((effect + MARGIN) * math.sqrt(n) / sd - Z)


def simulate(old, new, n, runs, suite, gate_kind):
    """How often a gate rejects, over runs of n cases drawn from the 1,600 at temperature 1, one sample."""
    rng, hits = random.Random(7), 0
    for r in range(runs):
        part = suite.replace(items=rng.sample(ITEMS, n))
        diff = run(part, feature(old), seeds=(r,)).compare(run(part, feature(new), seeds=(500 + r,)))
        iv = diff.interval
        hits += (iv.high < 0) if gate_kind == "detect" else (iv.low < -MARGIN)
    return hits / runs


if __name__ == "__main__":
    print("Part I")
    sd0, eff0 = sd_of("v4", "v5", S05["SUITE"])
    print(f"  v4 -> v5 at temperature 0, 200 cases: mean {eff0:.3f}, sd of a case's difference {sd0:.3f}")
    print(f"  cases to detect 3 points with 80% power: formula {n_for(sd0, DELTA)}, "
          f"items_for_power {items_for_power(sd0, DELTA)}; at 200: {power_detect(DELTA, sd0, 200):.3f}")
    print("Part II")
    hot = BIG.replace(decoding=Decoding(temperature=1.0))
    sd1, eff1 = sd_of("v4", "v5", hot, k=1)
    sd16, _ = sd_of("v4", "v5", hot, k=16)
    sigma_s2 = (sd1 ** 2 - sd16 ** 2) / (1 - 1 / 16)
    sigma_c2 = sd1 ** 2 - sigma_s2
    print(f"  v4 -> v5 at temperature 1, 1600 cases: mean {eff1:.3f}")
    print(f"  sd of a case's difference: k = 1 {sd1:.3f}, k = 16 {sd16:.3f}")
    print(f"  per case: sigma_c^2 {sigma_c2:.4f} (the case), sigma_s^2 {sigma_s2:.4f} (the sampling)")
    for k in (1, 2, 4, 16):
        n = n_for(math.sqrt(sigma_c2 + sigma_s2 / k), DELTA)
        print(f"  k {k:2d}: {n:5d} cases for 80% power, {2 * k * n:6d} calls per comparison")
    print(f"  power at 200 cases, k 1: {power_detect(DELTA, sd1, 200):.3f}")
    print("Part III")
    sd_null, _ = sd_of("v1", "v1", hot, k=1)
    n_null = n_for(sd_null, MARGIN)
    print(f"  v1 -> v1 at temperature 1: sd {sd_null:.3f}; cases for a no-change to pass 80% of runs: {n_null}")
    print(f"  bound gate, no change: accepts {accept_bound(0, sd_null, 200):.3f} at 200 cases, "
          f"{accept_bound(0, sd_null, n_null):.3f} at {n_null}")
    print("  simulated, 100 runs of 200 cases drawn from the 1600:")
    print(f"    detect gate rejects v4 -> v5 in {simulate('v4', 'v5', 200, 100, hot, 'detect'):.2f} "
          f"(formula {power_detect(DELTA, sd1, 200):.2f})")
    print(f"    bound gate rejects v1 -> v1 in {simulate('v1', 'v1', 200, 100, hot, 'bound'):.2f} "
          f"(formula {1 - accept_bound(0, sd_null, 200):.2f})")
    print("Part IV")
    p200 = power_detect(DELTA, sd1, 200)
    print(f"  30 changes a month, 30% of them 3-point regressions: {30 * 0.3 * (1 - p200):.1f} a month")
    print("  pass the detect gate at 200 cases, temperature 1, k 1")
