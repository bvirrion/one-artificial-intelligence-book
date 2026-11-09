import numpy as np
from lab.trace import diurnal_rate

MEAN, DAYS = 40.0, 14  # requests a second on average, over a generated fortnight from a Monday
DAY, LAG, CAPACITY = 24 * 60, 5, 6.0  # minutes; a new worker serves 5 minutes after the ask
# CAPACITY: requests a second one worker takes inside the TTFT target, from s03's knee.


def demand(seed=1, mean=MEAN, days=DAYS):
    """Requests a second, minute by minute: a daily cosine peaking at 14:00, a quieter weekend,
    and bursts, about two a day, that double the rate for ten minutes on average. Made up."""
    rng = np.random.default_rng(seed)
    minutes = np.arange(days * 24 * 60)
    rate = diurnal_rate(minutes / 60)
    for start in np.flatnonzero(rng.random(len(minutes)) < 2 / (24 * 60)):
        rate[start:start + int(rng.exponential(10)) + 1] *= 2
    return mean * rate / rate.mean()


def serving(wanted, lag=LAG, warm=0):
    """Workers serving each minute when a scale-down is at once and a scale-up takes lag
    minutes: a worker serves at minute m only if it was wanted at every minute from m - lag
    to m; or, up to warm more, at once from a warm pool (whose refill is taken to be quick)."""
    padded = np.concatenate([np.full(lag, wanted[0]), wanted])
    lagged = np.lib.stride_tricks.sliding_window_view(padded, lag + 1).min(axis=1)
    return np.minimum(wanted, lagged + warm)


def score(rate, workers, days):
    """Over the given days: the share of requests above the fleet's capacity; worker-hours."""
    m = slice(days.start * DAY, days.stop * DAY)
    over = np.maximum(0.0, rate[m] - workers[m] * CAPACITY)
    return over.sum() / rate[m].sum(), workers[m].sum() / 60


def reactive(rate, headroom):
    """Ask, each minute, for what the last minute seen needs, plus headroom."""
    seen = np.concatenate([[rate[0]], rate[:-1]])
    return np.ceil(seen * (1 + headroom) / CAPACITY)


def seasonal(rate, headroom, lag=LAG):
    """At each minute t, ask for what minute t + lag will need: the same minute yesterday,
    scaled by how the last hour seen compares with the same hour yesterday; never less than
    the reactive rule asks."""
    wanted, total = reactive(rate, headroom), np.concatenate([[0.0], np.cumsum(rate)])
    t = np.arange(DAY + 60, len(rate) - lag)
    level = (total[t] - total[t - 60]) / (total[t - DAY] - total[t - 60 - DAY])  # before t
    guess = rate[t + lag - DAY] * level
    wanted[t] = np.maximum(wanted[t], np.ceil(guess * (1 + headroom) / CAPACITY))
    return wanted


TARGET, SLOW = 0.005, 30  # at most 0.5 % of requests above capacity; workers take half an hour
past = [demand(seed) for seed in range(12, 22)]
fresh = [demand(seed) for seed in range(2, 12)]


def plan(rate, headroom, warm, days=range(7, 14)):
    """Share above capacity, and worker-hours with the warm pool paid all week."""
    above, hours = score(rate, serving(seasonal(rate, headroom, SLOW), SLOW, warm), days)
    return above, hours + warm * 24 * len(days)


options = [(h, w) for h in np.round(np.arange(0.0, 1.01, 0.05), 2) for w in range(0, 13, 2)]
meets = [o for o in options if all(plan(r, *o)[0] <= TARGET for r in past)]
headroom, warm = min(meets, key=lambda o: np.mean([plan(r, *o)[1] for r in past]))
workers = serving(seasonal(fresh[0], headroom, SLOW), SLOW, warm)[7 * DAY:]
print(f"plan: headroom {headroom:.0%}, warm pool {warm}; a fresh week runs {workers.min():.0f}"
      f" to {workers.max():.0f} workers, {workers.mean():.1f} on average, plus the pool")
for name, scale in (("as forecast", 1.0), ("30 % more demand", 1.3)):
    runs = [plan(r * scale, headroom, warm) for r in fresh]
    print(f"{name:17} above capacity: mean {np.mean([a for a, _ in runs]):.2%},"
          f" worst {max(a for a, _ in runs):.2%};"
          f" {np.mean([h for _, h in runs]):.0f} worker-hours a week")


def enough(n, fortnights):
    """A fixed fleet of n meets the target on every fortnight."""
    return all(score(r, np.full(len(r), n), range(7, 14))[0] <= TARGET for r in fortnights)


static = min(n for n in range(1, 100) if enough(n, past))
surprised = [score(r * 1.3, np.full(len(r), static), range(7, 14))[0] for r in fresh]
print(f"a fixed fleet meeting the target on the past fortnights: {static} workers,"
      f" {static * 24 * 7} worker-hours a week")
print(f"the fixed fleet with 30 % more demand: mean {np.mean(surprised):.2%} above capacity")
