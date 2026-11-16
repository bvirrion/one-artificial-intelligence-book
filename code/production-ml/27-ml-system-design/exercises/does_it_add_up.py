"""The problem: the feed's estimates against a small simulation of its day. Users and
their feed loads are generated; the day's requests land by the cycle of peak_factor.py;
each request asks 2,000 candidates of a ranker that costs 20 us each."""
import numpy as np

rng = np.random.default_rng(1)
USERS = 20e6
habit = rng.gamma(2.0, 4.0, 200_000)  # loads a day of a sample of users, mean 8
loads = rng.poisson(habit)
day = loads.mean() * USERS
minute = np.arange(1440)
shape = 1 + 0.7 * np.sin(2 * np.pi * (minute / 60 - 14) / 24)
shape += 0.6 * np.exp(-0.5 * ((minute / 60 - 21) / 0.75) ** 2)
per_second = rng.poisson(day / 1440 * shape / shape.mean()) / 60
peak = per_second.max()
cores = peak * 2_000 * 20e-6 * 1.3
print(f"Part I: loads a user a day {loads.mean():.2f}; requests a day {day / 1e6:.1f} M; "
      f"peak minute {peak:.0f} req/s ({peak / per_second.mean():.2f} x the mean); "
      f"estimate 4,630 at 2.5 x")
print(f"Part II: cores at the measured peak with 30 % headroom {cores:.0f} (estimate 241)")
core_hours = per_second.sum() * 60 * 2_000 * 20e-6 / 3600
cost = core_hours * 0.04 / 0.5 / (day / 1e6)
print(f"Part III: ranking core-hours in the day {core_hours:,.0f}; at $0.04 a core-hour "
      f"and half the capacity busy, ${cost:.2f} per million requests (estimate: 45 ms "
      "of CPU gives $1.00 of the $1.56 compute)")
print(f"storage: 50 M int8 vectors of 64 dimensions, "
      f"{50e6 * 64 / 1e9:.1f} GB; float32 {50e6 * 64 * 4 / 1e9:.1f} GB")
