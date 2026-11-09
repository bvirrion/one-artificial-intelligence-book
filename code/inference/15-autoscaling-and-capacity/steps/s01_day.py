import numpy as np
from lab.trace import diurnal_rate

MEAN, DAYS = 40.0, 14  # requests a second on average, over a generated fortnight from a Monday


def demand(seed=1, mean=MEAN, days=DAYS):
    """Requests a second, minute by minute: a daily cosine peaking at 14:00, a quieter weekend,
    and bursts, about two a day, that double the rate for ten minutes on average. Made up."""
    rng = np.random.default_rng(seed)
    minutes = np.arange(days * 24 * 60)
    rate = diurnal_rate(minutes / 60)
    for start in np.flatnonzero(rng.random(len(minutes)) < 2 / (24 * 60)):
        rate[start:start + int(rng.exponential(10)) + 1] *= 2
    return mean * rate / rate.mean()


rate = demand()
hourly = rate.reshape(-1, 60).mean(axis=1)


def autocorrelation(x, lag):
    return float(np.corrcoef(x[:-lag], x[lag:])[0, 1])


days = rate.reshape(DAYS, -1).mean(axis=1)
weekend = np.arange(DAYS) % 7 >= 5
print(f"{len(rate):,} minutes, mean {rate.mean():.1f} requests a second")
print(f"busiest minute {rate.max() / rate.mean():.2f} x the mean,"
      f" quietest {rate.min() / rate.mean():.2f} x")
print(f"busiest hour {hourly.max() / rate.mean():.2f} x the mean;"
      f" weekend days {days[weekend].mean():.1f}"
      f" a second against weekdays {days[~weekend].mean():.1f}")
print(f"minutes above 1.5 x the mean: {np.mean(rate > 1.5 * rate.mean()):.1%}")
for lag, name in ((1, "an hour"), (24, "a day"), (168, "a week")):
    print(f"autocorrelation of the hourly rate at {name}: {autocorrelation(hourly, lag):.3f}")
