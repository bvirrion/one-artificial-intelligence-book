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


def serving(wanted, lag=LAG):
    """Workers serving each minute when a scale-down is at once and a scale-up takes lag
    minutes: a worker serves at minute m only if it was wanted at every minute from m - lag
    to m."""
    padded = np.concatenate([np.full(lag, wanted[0]), wanted])
    return np.lib.stride_tricks.sliding_window_view(padded, lag + 1).min(axis=1)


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


rate, week2 = demand(), range(7, 14)
print("lag (min)  headroom   reactive: above capacity  hours"
      "   seasonal: above capacity  hours")
for lag in (5, 30, 60):
    for headroom in (0.0, 0.1):
        r = score(rate, serving(reactive(rate, headroom), lag), week2)
        s = score(rate, serving(seasonal(rate, headroom, lag), lag), week2)
        print(f"{lag:9} {headroom:9.0%} {r[0]:24.2%} {r[1]:6.0f} {s[0]:26.2%} {s[1]:6.0f}")
