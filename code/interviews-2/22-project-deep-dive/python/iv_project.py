"""Every number in the answers of Book 21, chapter 22 (Your Project in Depth): the minimum detectable gain of a small
test set, the optimism of picking the best of many configurations on the test set, the spread of seeds read off
their range, the noise of a paired comparison, the full cost of repeating a result, the spread of timing runs, the
attenuation of a gain judged by an imperfect grader, the cost per token at two batch sizes, and a month's plan of
runs. Seeded simulations check each formula."""
import math

import numpy as np

PEAK = 1e15
BANDWIDTH = 3e12


def binom_se(p, n):
    return math.sqrt(p * (1 - p) / n)


# q7: the majority baseline.
def majority(counts=(900, 100)):
    return max(counts) / sum(counts)


# q8: the seed spread from the range of five seeds.
D2 = {2: 1.128, 3: 1.693, 4: 2.059, 5: 2.326, 10: 3.078}


def sd_from_range(low, high, n):
    return (high - low) / D2[n]


def d2_check(n=5, trials=200_000, seed=0):
    x = np.random.default_rng(seed).normal(0, 1, (trials, n))
    return float((x.max(1) - x.min(1)).mean())


# q9: the smallest gain a test set can show.
def mde_unpaired(p=0.8, n=300, z=2.80):
    return z * math.sqrt(2 * p * (1 - p) / n)


def mde_paired(discordant=0.10, n=300, z=2.80):
    return z * math.sqrt(discordant / n)


# q10: choosing the best of many configurations by test score.
def best_of(k=20, p=0.8, n=500, trials=20_000, seed=0):
    rng = np.random.default_rng(seed)
    scores = rng.binomial(n, p, (trials, k)) / n
    return float(scores.max(1).mean() - p), binom_se(p, n)


def expected_max_normal(k=20, trials=200_000, seed=1):
    return float(np.random.default_rng(seed).normal(0, 1, (trials, k)).max(1).mean())


# q12: a small model chosen for cost.
def serving_cost(per_million_small=0.10, per_million_large=0.70, tokens_per_day=2e9, days=365):
    return {"small": per_million_small * tokens_per_day / 1e6 * days,
            "large": per_million_large * tokens_per_day / 1e6 * days}


# q17: a paired gain against its noise.
def paired_z(gain=0.012, discordant=0.09, n=1000):
    se = math.sqrt((discordant - gain**2) / n)
    return se, gain / se


def needed_items(gain=0.012, discordant=0.09, z=2.80):
    return (z / gain) ** 2 * discordant


# q18: what repeating a result costs.
def repeat_cost(gpus=8, hours=48, sweep=12, sweep_fraction=0.25, failures=0.15, price=2.0):
    final = gpus * hours
    sweeping = sweep * gpus * hours * sweep_fraction
    total = (final + sweeping) * (1 + failures)
    return final, sweeping, total, total * price


# q19: timing runs with a warm-up.
def timings(n=50, warm=5, base_ms=10.0, speedup=1.8, sigma=0.08, warm_factor=4.0, seed=0, boot=5000):
    rng = np.random.default_rng(seed)
    old = base_ms * rng.lognormal(0, sigma, n)
    new = base_ms / speedup * rng.lognormal(0, sigma, n)
    new[:warm] *= warm_factor  # the new code compiles its kernels on the first calls
    naive = old.mean() / new.mean()
    steady = old[warm:].mean() / new[warm:].mean()
    medians = np.median(old) / np.median(new)
    idx = rng.integers(warm, n, (boot, n - warm))
    ratios = old[idx].mean(1) / new[rng.integers(warm, n, (boot, n - warm))].mean(1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return float(naive), float(steady), float(medians), float(lo), float(hi)


# q20: a gain judged by an imperfect grader.
def deattenuate(observed, agree=0.85):
    """True accuracy from the accuracy a grader reports, if it errs symmetrically with probability 1 - agree."""
    return (observed - (1 - agree)) / (2 * agree - 1)


def judged_sim(p_true=(0.671, 0.729), n=500, agree=0.85, trials=20_000, seed=3):
    rng = np.random.default_rng(seed)
    out = []
    for p in p_true:
        right = rng.random((trials, n)) < p
        flip = rng.random((trials, n)) > agree
        out.append(float((right ^ flip).mean()))
    return out


# q21: cost per token at two batch sizes, on the roofline.
def cost_per_million(params=7e9, batch=4, mfu=0.5, price=2.0):
    step = max(2 * params / BANDWIDTH, 2 * params * batch / (mfu * PEAK))
    tps = batch / step
    return tps, price / 3600 / tps * 1e6


# q24: a month of evenings.
def month_plan(hours=40.0, run_min=25.0, variants=4, seeds=5, ablations=3):
    runs = hours * 60 / run_min
    main = variants * seeds
    abl = ablations * seeds
    return runs, main, abl, runs - main - abl


# q25: a one-page defence.
def defence(n=500, system=0.71, baseline=0.64, discordant=0.15, people=200, agree=0.88):
    gain = system - baseline
    se = math.sqrt((discordant - gain**2) / n)
    return {"gain": gain, "se": se, "lo": gain - 1.96 * se, "hi": gain + 1.96 * se,
            "se_people": binom_se(agree, people)}


KV_7B = 2 * 32 * 8 * 128 * 2  # bytes per token of cache: 32 layers, 8 key-value heads of 128, bf16


def cost_per_million_kv(params=7e9, batch=4, context=1000, kv=KV_7B, mfu=0.5, price=2.0):
    """q21 with the cache: each step also reads every sequence's keys and values."""
    step = max((2 * params + batch * context * kv) / BANDWIDTH, 2 * params * batch / (mfu * PEAK))
    tps = batch / step
    return tps, price / 3600 / tps * 1e6, step
