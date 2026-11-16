"""What ch. 28 relies on, on small constructed inputs and without the generated world:
the linearised ratio has the arms' ratios as its means and the delta method's variance,
and the always-valid half-width is where lab.expsim's always-valid p-value equals alpha."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
from kit import always_valid_half, per_order  # noqa: E402
from lab import expsim  # noqa: E402


def sample(seed=0, n=4_000):
    rng = np.random.default_rng(seed)
    den = rng.integers(1, 12, n).astype(float)  # orders per shopper
    num = rng.gamma(2.0, 4.0, n) * den  # revenue, clustered by shopper
    return num, den, np.repeat([0, 1], n // 2)


def test_linearised_means_are_the_ratios():
    num, den, a = sample()
    z = per_order(num, den, a)
    for g in (0, 1):
        assert np.isclose(z[a == g].mean(), num[a == g].sum() / den[a == g].sum())


def test_linearised_variance_is_the_delta_method():
    num, den, a = sample(1)
    z = per_order(num, den, a)
    m = a == 0
    x, y = num[m], den[m]
    r = x.sum() / y.sum()
    delta = (x.var(ddof=1) - 2 * r * np.cov(x, y)[0, 1] + r**2 * y.var(ddof=1)) \
        / (len(x) * y.mean() ** 2)
    assert np.isclose(z[m].var(ddof=1) / m.sum(), delta)


def test_always_valid_half_inverts_the_p_value():
    num, den, a = sample(2)
    z = per_order(num, den, a)
    half = always_valid_half(z, a, tau=1.0, alpha=0.05)
    v = z[a == 0].var(ddof=1) + z[a == 1].var(ddof=1)
    n = min(np.sum(a == 0), np.sum(a == 1))
    assert np.isclose(expsim.always_valid_p(half, n, v, 1.0), 0.05)
    assert expsim.always_valid_p(0.9 * half, n, v, 1.0) > 0.05
    r = expsim.difference(z, a)
    assert half > r.high - r.estimate  # wider than the fixed-horizon interval
