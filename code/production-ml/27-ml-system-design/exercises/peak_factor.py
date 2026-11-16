"""Exercise 5: a day of feed requests, generated minute by minute with a daily cycle,
and its peak over its mean when averaged over a minute, an hour and the whole day."""
import numpy as np

rng = np.random.default_rng(0)
minute = np.arange(1440)
shape = 1 + 0.7 * np.sin(2 * np.pi * (minute / 60 - 14) / 24)  # busiest about 20:00
shape += 0.6 * np.exp(-0.5 * ((minute / 60 - 21) / 0.75) ** 2)  # an evening rush
rate = 160e6 / 86_400 * shape / shape.mean()  # requests a second, a day of 160 M
counts = rng.poisson(rate * 60)  # requests in each minute
per_second = counts / 60
hourly = per_second.reshape(24, 60).mean(axis=1)
print(f"requests in the day: {counts.sum() / 1e6:.1f} M; mean {per_second.mean():.0f} "
      "req/s")
print(f"peak over mean: busiest minute {per_second.max() / per_second.mean():.2f}, "
      f"busiest hour {hourly.max() / per_second.mean():.2f}")
print(f"busiest hour's share of the day's requests: {hourly.max() / hourly.sum():.3f}")
seconds = rng.poisson(np.repeat(rate, 60))  # one draw per second
print(f"busiest second: {seconds.max() / per_second.mean():.2f} times the mean")
