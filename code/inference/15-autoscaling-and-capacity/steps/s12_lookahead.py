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


TARGET, SLOW = 0.005, 30  # at most 0.5 % of requests above capacity; workers take half an hour
GRID = np.round(np.arange(0.0, 1.01, 0.05), 2)


def plan(rate, headroom, days=range(7, 14)):
    return score(rate, serving(seasonal(rate, headroom, SLOW), SLOW), days)


def cheapest(fortnights):
    """The least headroom whose share above capacity meets the target on every fortnight."""
    return next(h for h in GRID if all(plan(r, h)[0] <= TARGET for r in fortnights))


rate = demand()
tuned = cheapest([rate])  # chosen on the week it then reports
fresh = [demand(seed) for seed in range(2, 12)]  # fortnights the plan has not seen
print(f"tuned on its own week: headroom {tuned:.0%},"
      f" reports {plan(rate, tuned)[0]:.2%} above capacity")
above = [plan(r, tuned)[0] for r in fresh]
print(f"the same headroom on 10 fresh fortnights: mean {np.mean(above):.2%},"
      f" worst {max(above):.2%},"
      f" {sum(a > TARGET for a in above)} of 10 above the target")
past = [demand(seed) for seed in range(12, 22)]  # the honest way: fortnights already gone
honest = cheapest(past)
above = [plan(r, honest)[0] for r in fresh]
print(f"chosen on 10 past fortnights: headroom {honest:.0%};"
      f" fresh: mean {np.mean(above):.2%},"
      f" worst {max(above):.2%}, {sum(a > TARGET for a in above)} of 10 above")
print(f"worker-hours a week: {np.mean([plan(r, honest)[1] for r in fresh]):.0f},"
      f" against the {plan(rate, tuned)[1]:.0f} the tuned plan reported")
