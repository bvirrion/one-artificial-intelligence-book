"""Statistics for comparing models on an eval (Book 11 ch. 2): intervals, paired tests, power, corrections.

Every function takes plain sequences of per-item scores (0/1 or any number) and returns plain values or an Interval,
so a chapter can print them and a test can check them. Nothing here trains or loads a model. Intervals are normal
approximations unless their method says otherwise; `clusters` (one label per item) gives the clustered standard error,
for items that come in families or share a template, which are not independent draws.

    from lab.evalstats import mean_ci, paired_diff, mcnemar, permutation_test, items_for_power, holm, bh
    paired_diff(scores_b, scores_a, clusters=families)   # Interval of mean(b - a), clustered

Frozen at the end of Book 11's lab stint (see sources/evaluation/LAB_INTERFACE.md): additions go in a new module.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

from lab.quality import wilson

__all__ = ["Interval", "Test", "McNemar", "z_for", "mean_ci", "clustered_se", "paired_diff", "unpaired_diff",
           "paired_bootstrap", "mcnemar", "permutation_test", "power_paired", "items_for_power", "mde", "holm", "bh",
           "wilson"]


@dataclass(frozen=True)
class Interval:
    """An estimate with a two-sided interval at `level`; se is the standard error the interval came from (nan for a
    bootstrap or Wilson interval), n the number of items, method how it was made."""
    estimate: float
    low: float
    high: float
    se: float
    n: int
    method: str
    level: float = 0.95

    @property
    def width(self) -> float:
        return self.high - self.low

    def covers(self, value: float) -> bool:
        return self.low <= value <= self.high

    def excludes_zero(self) -> bool:
        return not self.covers(0.0)

    def fmt(self, digits: int = 3) -> str:
        return f"{self.estimate:.{digits}f} [{self.low:.{digits}f}, {self.high:.{digits}f}]"

    def __str__(self) -> str:
        return self.fmt()


@dataclass(frozen=True)
class Test:
    """A test of a difference: its statistic, two-sided p-value, and the interval of the difference."""
    statistic: float
    p: float
    interval: Interval


@dataclass(frozen=True)
class McNemar:
    """Exact McNemar test on paired 0/1 scores: b01 items only b got right, b10 items only a got right."""
    b01: int
    b10: int
    p: float


def z_for(level: float = 0.95) -> float:
    """The normal quantile of a two-sided interval at `level` (1.96 at 0.95)."""
    return float(stats.norm.ppf(0.5 + level / 2))


def _array(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or len(a) == 0:
        raise ValueError("expected a non-empty 1-D sequence of scores")
    return a


def clustered_se(x, clusters) -> float:
    """Standard error of the mean of x when items in one cluster are not independent.

    se^2 = C / (C - 1) * sum over clusters c of (sum of x_i - mean in c)^2 / n^2, with C clusters and n items: the
    sandwich estimator with the usual small-sample factor. With one item per cluster it is the naive se with ddof 1."""
    a = _array(x)
    labels = list(clusters)
    if len(labels) != len(a):
        raise ValueError("one cluster label per item")
    centred = a - a.mean()
    sums: dict = {}
    for label, value in zip(labels, centred, strict=True):
        sums[label] = sums.get(label, 0.0) + value
    c = len(sums)
    if c < 2:
        return float("nan")
    return math.sqrt(c / (c - 1) * sum(s * s for s in sums.values())) / len(a)


def mean_ci(x, clusters=None, level: float = 0.95, method: str = "normal") -> Interval:
    """The mean of x with its interval. method "normal" (naive or, with clusters, clustered se) or "wilson" (0/1
    scores, no clusters)."""
    a = _array(x)
    n = len(a)
    if method == "wilson":
        if clusters is not None or not np.isin(a, (0.0, 1.0)).all():
            raise ValueError("wilson needs 0/1 scores and no clusters")
        low, high = wilson(int(a.sum()), n, z_for(level))
        return Interval(float(a.mean()), low, high, float("nan"), n, "wilson", level)
    if method != "normal":
        raise ValueError(f"unknown method {method!r}")
    if clusters is None:
        se = float(a.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
        name = "normal"
    else:
        se = clustered_se(a, clusters)
        name = "clustered"
    z = z_for(level)
    m = float(a.mean())
    return Interval(m, m - z * se, m + z * se, se, n, name, level)


def _pairs(a, b):
    x, y = _array(a), _array(b)
    if len(x) != len(y):
        raise ValueError("paired scores need the same items, in the same order")
    return x, y


def paired_diff(a, b, clusters=None, level: float = 0.95) -> Test:
    """mean(a - b) over the same items, with its interval and a two-sided z-test of zero difference."""
    x, y = _pairs(a, b)
    iv = mean_ci(x - y, clusters=clusters, level=level)
    iv = Interval(iv.estimate, iv.low, iv.high, iv.se, iv.n, "paired " + iv.method, level)
    return _z_test(iv)


def unpaired_diff(a, b, level: float = 0.95) -> Test:
    """mean(a) - mean(b) as if a and b were scores of different items: the test that ignores pairing."""
    x, y = _array(a), _array(b)
    se = math.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
    d = float(x.mean() - y.mean())
    z = z_for(level)
    return _z_test(Interval(d, d - z * se, d + z * se, se, len(x) + len(y), "unpaired normal", level))


def _z_test(iv: Interval) -> Test:
    if not iv.se > 0:
        return Test(float("nan"), 1.0 if iv.estimate == 0 else 0.0, iv)
    zstat = iv.estimate / iv.se
    return Test(zstat, float(2 * stats.norm.sf(abs(zstat))), iv)


def paired_bootstrap(a, b, n: int = 10_000, seed: int = 0, clusters=None, level: float = 0.95) -> Interval:
    """Percentile bootstrap interval of mean(a - b): resample items, or whole clusters when clusters is given."""
    x, y = _pairs(a, b)
    d = x - y
    rng = np.random.default_rng(seed)
    if clusters is None:
        draws = rng.integers(0, len(d), size=(n, len(d)))
        means = d[draws].mean(axis=1)
    else:
        labels = list(clusters)
        groups: dict = {}
        for i, label in enumerate(labels):
            groups.setdefault(label, []).append(i)
        sums = np.array([d[idx].sum() for idx in groups.values()])
        sizes = np.array([len(idx) for idx in groups.values()], dtype=float)
        pick = rng.integers(0, len(sums), size=(n, len(sums)))
        means = sums[pick].sum(axis=1) / sizes[pick].sum(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return Interval(float(d.mean()), float(low), float(high), float("nan"), len(d), "bootstrap", level)


def mcnemar(a, b) -> McNemar:
    """Exact two-sided McNemar test of paired 0/1 scores: only the items the two disagree on carry information."""
    x, y = _pairs(a, b)
    if not (np.isin(x, (0.0, 1.0)).all() and np.isin(y, (0.0, 1.0)).all()):
        raise ValueError("McNemar needs 0/1 scores")
    b01 = int(((x == 0) & (y == 1)).sum())
    b10 = int(((x == 1) & (y == 0)).sum())
    m = b01 + b10
    p = 1.0 if m == 0 else min(1.0, 2 * float(stats.binom.cdf(min(b01, b10), m, 0.5)))
    return McNemar(b01, b10, p)


def permutation_test(a, b, n: int = 10_000, seed: int = 0, clusters=None) -> float:
    """Two-sided p-value of mean(a - b) = 0 by swapping each item's (or each cluster's) two scores at random.

    Counts draws at least as far from zero as the observed difference, and returns (count + 1) / (n + 1)."""
    x, y = _pairs(a, b)
    d = x - y
    if clusters is not None:
        groups: dict = {}
        for value, label in zip(d, clusters, strict=True):
            groups[label] = groups.get(label, 0.0) + value
        d = np.array(list(groups.values()))
    observed = abs(d.sum())
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n, len(d)))
    count = int((np.abs(signs @ d) >= observed - 1e-12).sum())
    return (count + 1) / (n + 1)


def power_paired(sd_diff: float, delta: float, n: int, alpha: float = 0.05) -> float:
    """Chance a two-sided paired z-test at alpha rejects when the true mean difference is delta, with n items whose
    per-item differences have standard deviation sd_diff."""
    if n <= 0 or sd_diff <= 0:
        raise ValueError("need n > 0 and sd_diff > 0")
    z = z_for(1 - alpha)
    shift = abs(delta) / (sd_diff / math.sqrt(n))
    return float(stats.norm.sf(z - shift) + stats.norm.cdf(-z - shift))


def items_for_power(sd_diff: float, delta: float, power: float = 0.8, alpha: float = 0.05) -> int:
    """Smallest n at which power_paired reaches `power` (the normal formula ((z_a + z_b) sd / delta)^2, rounded up,
    then checked)."""
    if delta == 0:
        raise ValueError("delta must be non-zero")
    n = max(1, math.ceil(((z_for(1 - alpha) + stats.norm.ppf(power)) * sd_diff / abs(delta)) ** 2))
    while n > 1 and power_paired(sd_diff, delta, n - 1, alpha) >= power:
        n -= 1
    while power_paired(sd_diff, delta, n, alpha) < power:
        n += 1
    return n


def mde(sd_diff: float, n: int, power: float = 0.8, alpha: float = 0.05) -> float:
    """Minimum detectable effect: the smallest true difference a paired test with n items detects with `power`."""
    return float((z_for(1 - alpha) + stats.norm.ppf(power)) * sd_diff / math.sqrt(n))


def holm(pvalues, alpha: float = 0.05) -> list[bool]:
    """Holm's step-down correction: which tests reject while keeping the chance of any false rejection at most alpha.

    The same procedure as lab.verify.holm (whose default alpha is 0.01), without importing torch."""
    p = np.asarray(pvalues, dtype=float)
    reject = np.zeros(len(p), dtype=bool)
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        if p[i] > alpha / (len(p) - rank):
            break
        reject[i] = True
    return reject.tolist()


def bh(pvalues, q: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg: which tests reject while keeping the expected share of false rejections at most q."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    below = p[order] <= q * np.arange(1, m + 1) / m
    reject = np.zeros(m, dtype=bool)
    if below.any():
        k = int(np.nonzero(below)[0].max())
        reject[order[:k + 1]] = True
    return reject.tolist()
