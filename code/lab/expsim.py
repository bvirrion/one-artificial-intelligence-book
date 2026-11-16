"""Experiments on the generated shop's traffic: Book 15's A/B-test simulator and analysis.

Written in ch. 22 (A/B tests) and used again in ch. 26 and 28. Everything is generated
and seeded; the text says so. Two halves:

Traffic
    make_traffic(seed, users, days, bots) -> Traffic: users who arrive over `days` days,
        each with a visit rate, a chance of buying per session, a spend per order drawn
        from a heavy-tailed distribution, the spend and sessions of the 28 days before
        the test (0 for new users), and a bot flag (bots visit often and never buy).
    run(traffic, arm, effect, seed) -> Sessions: one row per session, with the day, the
        purchase, its revenue, the page's latency and a refund flag. The same seed gives
        the same sessions and the same random draws whatever the assignment, so an arm
        changes an outcome only through `effect` (common random numbers).
    Effect(conversion, revenue, latency_ms, refund): the treatment's relative lifts in
        conversion and spend per order, its added latency, and its change in the refund
        chance; Effect() is an A/A test.
    per_user(sessions, n, days) -> dict of (n,) arrays, cumulated up to each day if
        `days` is given: shape (n, days).
    bot_filter(traffic, arm, broken_arm) -> the users a post-assignment bot filter keeps.

Analysis (any per-user arrays: the shop's, or another chapter's)
    bucket(ids, salt) -> a number in [0, 1) per id, from a hash of the salt and the id.
    assign(ids, salt, shares) -> arm per id, from its bucket: stable and balanced.
    srm(arm, shares) -> (chi-square, p): the sample-ratio mismatch check.
    difference(y, arm) -> Result: treatment minus control mean, its standard error,
        95 % interval and two-sided p-value; relative=True gives the lift over control by
        the delta method.
    cuped(y, x, arm) -> y adjusted by the pre-period covariate x (theta from both arms).
    msprt(y, arm, tau) -> always-valid p-value of a mixture sequential test on the
        difference in means (normal mixture with scale tau); always_valid_p(diff, n,
        v, tau) computes it from summaries, for many looks at once.
"""
import hashlib
from dataclasses import dataclass

import numpy as np
from scipy import stats

DAYS = 14
PRE_DAYS = 28


@dataclass
class Traffic:
    user: np.ndarray        # (n,) int64 ids
    arrival: np.ndarray     # (n,) first day of the test the user visits, 0..days-1
    rate: np.ndarray        # (n,) expected sessions per day once arrived
    buy: np.ndarray         # (n,) chance that a session ends in an order
    basket: np.ndarray      # (n,) the user's typical spend per order
    pre_spend: np.ndarray   # (n,) spend in the PRE_DAYS days before the test
    pre_sessions: np.ndarray  # (n,) sessions in the PRE_DAYS days before the test
    bot: np.ndarray         # (n,) bool
    days: int

    @property
    def n(self) -> int:
        return len(self.user)


@dataclass(frozen=True)
class Effect:
    conversion: float = 0.0   # relative change in the chance a session buys
    revenue: float = 0.0      # relative change in spend per order
    latency_ms: float = 0.0   # added page latency
    refund: float = 0.0       # added chance that an order is refunded


@dataclass
class Sessions:
    user: np.ndarray       # index into the traffic's users
    day: np.ndarray
    order: np.ndarray      # bool
    revenue: np.ndarray    # 0 where no order
    latency_ms: np.ndarray
    refund: np.ndarray     # bool, only where an order


@dataclass(frozen=True)
class Result:
    estimate: float
    se: float
    low: float
    high: float
    p: float
    control: float
    treatment: float

    def __str__(self) -> str:
        return (f"{self.estimate:+.4g} [{self.low:+.4g}, {self.high:+.4g}], "
                f"p = {self.p:.3f}")


def make_traffic(seed: int = 0, users: int = 100_000, days: int = DAYS,
                 bots: float = 0.05) -> Traffic:
    """`users` people (a share `bots` of them bots) arriving over `days` days."""
    rng = np.random.default_rng([seed, 22])
    n = users
    weekday = np.array([1.15, 1.05, 1.0, 1.0, 1.05, 0.85, 0.9])  # Monday first
    w = np.resize(weekday, days) * np.exp(-0.08 * np.arange(days))  # newcomers thin out
    arrival = rng.choice(days, n, p=w / w.sum())
    rate = rng.gamma(0.6, 0.6, n)  # sessions a day after arrival, mean 0.36
    buy = rng.beta(0.5, 9.0, n)  # mean about 0.053
    basket = np.exp(rng.normal(3.6, 0.9, n))  # median $37, mean about $55
    whale = rng.random(n) < 0.002
    basket[whale] *= rng.pareto(2.5, whale.sum()) * 4 + 3
    returning = rng.random(n) < 0.6
    pre_orders = rng.poisson(rate * buy * PRE_DAYS * 1.3) * returning
    pre_spend = np.where(pre_orders > 0,
                         basket * rng.gamma(np.maximum(pre_orders, 1), 1.0), 0.0)
    bot = rng.random(n) < bots
    rate[bot] = rng.uniform(2.0, 6.0, bot.sum())
    buy[bot] = 0.0
    pre_spend[bot] = 0.0
    pre_sessions = rng.poisson(rate * PRE_DAYS) * (returning | bot)
    ids = rng.permutation(10 * n)[:n].astype(np.int64) + 1_000_000
    return Traffic(ids, arrival, rate, buy, basket, pre_spend, pre_sessions, bot, days)


def run(traffic: Traffic, arm=None, effect: Effect | None = None, seed: int = 0) -> Sessions:
    """Every session of the test. `arm` is 0 (control) or 1 (treatment) per user; the
    treatment's outcomes differ only through `effect`."""
    t, effect = traffic, effect or Effect()
    arm = np.zeros(t.n, dtype=int) if arm is None else np.asarray(arm)
    rng = np.random.default_rng([seed, 2201])
    active = np.clip(t.days - t.arrival, 0, None)
    count = rng.poisson(t.rate * active) + 1  # the arrival visit, then the others
    user = np.repeat(np.arange(t.n), count)
    first = np.r_[0, np.cumsum(count)[:-1]]
    offset = rng.random(len(user)) * np.repeat(active, count)
    day = t.arrival[user] + np.floor(offset).astype(int)
    day[first] = t.arrival  # the first session is on the arrival day
    day = np.minimum(day, t.days - 1)
    treated = arm[user] == 1
    u_buy, u_size, u_ref = rng.random(len(user)), rng.lognormal(0, 0.5, len(user)), \
        rng.random(len(user))
    chance = t.buy[user] * np.where(treated, 1 + effect.conversion, 1.0)
    order = u_buy < chance
    spend = t.basket[user] * u_size * np.exp(-0.125)  # mean of u_size is 1
    revenue = np.where(order, spend * np.where(treated, 1 + effect.revenue, 1.0), 0.0)
    latency = rng.gamma(4.0, 60.0, len(user)) + np.where(treated, effect.latency_ms, 0.0)
    refund = order & (u_ref < 0.05 + np.where(treated, effect.refund, 0.0))
    o = np.lexsort((day, user))
    return Sessions(user[o], day[o], order[o], revenue[o], latency[o], refund[o])


def per_user(s: Sessions, n: int, days: int | None = None) -> dict:
    """Sessions, orders, revenue, refunds and mean latency per user; with `days`, each
    as an (n, days) array cumulated up to the end of each day."""
    if days is None:
        out = {k: np.bincount(s.user, w, minlength=n) for k, w in
               (("sessions", None), ("orders", s.order), ("revenue", s.revenue),
                ("refunds", s.refund), ("latency", s.latency_ms))}
        out["latency"] = out["latency"] / np.maximum(out["sessions"], 1)
        out["converted"] = (out["orders"] > 0).astype(float)
        return out
    out = {}
    for k, w in (("sessions", None), ("orders", s.order), ("revenue", s.revenue)):
        m = np.zeros((n, days))
        np.add.at(m, (s.user, s.day), 1.0 if w is None else w)
        out[k] = np.cumsum(m, axis=1)
    out["converted"] = (out["orders"] > 0).astype(float)
    return out


def bot_filter(traffic: Traffic, arm, broken_arm: int | None = None, seed: int = 0):
    """The users a bot filter run after assignment keeps. It flags users whose page
    loads lack the old page's timing beacon: every bot, and 1 % of people with blocked
    scripts. If `broken_arm` is 0 or 1, that arm's page sends the beacon from every
    client, bots included, and the filter there catches no bot."""
    rng = np.random.default_rng([seed, 2202])
    arm = np.asarray(arm)
    flagged = traffic.bot | (rng.random(traffic.n) < 0.01)
    if broken_arm is not None:
        flagged &= ~(traffic.bot & (arm == broken_arm))
    return ~flagged


def bucket(ids, salt: str) -> np.ndarray:
    """A number in [0, 1) for each id, fixed by the id and the salt: the id mixed with
    a 64-bit key from sha256(salt) by the splitmix64 finaliser."""
    key = np.uint64(int.from_bytes(hashlib.sha256(salt.encode()).digest()[:8], "big"))
    x = np.asarray(ids).astype(np.uint64) ^ key
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / 2.0**53


def assign(ids, salt: str, shares=(0.5, 0.5)) -> np.ndarray:
    """Arm of each id: its bucket cut at the cumulative shares. The same id and salt
    always get the same arm; another salt gives an independent assignment."""
    return np.searchsorted(np.cumsum(shares)[:-1] / np.sum(shares), bucket(ids, salt),
                           side="right")


def srm(arm, shares=(0.5, 0.5)) -> tuple[float, float]:
    """Chi-square test that the arms' counts match the planned shares."""
    counts = np.bincount(np.asarray(arm), minlength=len(shares))
    expected = np.asarray(shares) / np.sum(shares) * counts.sum()
    chi2, p = stats.chisquare(counts, expected)
    return float(chi2), float(p)


def difference(y, arm, relative: bool = False, level: float = 0.95) -> Result:
    """Treatment (arm 1) minus control (arm 0) in mean y, or the relative lift
    mean_t / mean_c - 1 with its delta-method standard error."""
    y, arm = np.asarray(y, dtype=float), np.asarray(arm)
    a, b = y[arm == 0], y[arm == 1]
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    if relative:
        est = mb / ma - 1
        se = np.sqrt(vb / ma**2 + mb**2 * va / ma**4)
    else:
        est, se = mb - ma, np.sqrt(va + vb)
    z = stats.norm.ppf(0.5 + level / 2)
    p = 2 * stats.norm.sf(abs(est) / se) if se > 0 else 1.0
    return Result(float(est), float(se), float(est - z * se), float(est + z * se),
                  float(p), float(ma), float(mb))


def cuped(y, x, arm=None) -> np.ndarray:
    """y - theta (x - mean x), theta = cov(y, x) / var(x) over all users: the same
    mean, less variance when x predicts y. x must be measured before the test."""
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    theta = np.cov(y, x)[0, 1] / x.var(ddof=1)
    return y - theta * (x - x.mean())


def msprt(y, arm, tau: float, sigma2: float | None = None) -> float:
    """Always-valid p-value, 1 / Lambda, of the normal-mixture sequential probability
    ratio test of zero difference in means (Johari et al.), with mixing scale tau on the
    difference and sigma2 the variance of one user's outcome (estimated if None). Take
    the running minimum over looks: it may be checked after every look."""
    y, arm = np.asarray(y, dtype=float), np.asarray(arm)
    a, b = y[arm == 0], y[arm == 1]
    n = min(len(a), len(b))
    if n < 2:
        return 1.0
    s2 = (a.var(ddof=1) + b.var(ddof=1)) / 2 if sigma2 is None else sigma2
    return float(always_valid_p(b.mean() - a.mean(), n, 2 * s2, tau))


def always_valid_p(diff, n, v, tau):
    """msprt's p-value from summaries, elementwise: the difference in means `diff`
    after n users an arm, v the variance of one treatment-minus-control pair."""
    diff, n, v = np.asarray(diff, float), np.asarray(n, float), np.asarray(v, float)
    t2 = tau**2
    log_lam = 0.5 * np.log(v / (v + n * t2)) + n**2 * t2 * diff**2 / (2 * v * (v + n * t2))
    return np.minimum(1.0, np.exp(-log_lam))
