"""Forecasting serving demand for a capacity plan (chapter 25)."""
import numpy as np

rng = np.random.default_rng(0)
DAYS, PER_WORKER = 56, 400  # a worker serves 400 requests a minute within its target
minute = np.arange(DAYS * 1440)
day, clock = minute // 1440, minute % 1440 / 60  # day 0 is a Monday
daily = 1 + 0.6 * np.sin(2 * np.pi * (clock - 9) / 24)  # busiest at 15:00
weekly = np.where(day % 7 >= 5, 0.75, 1.0)
hour = np.arange(DAYS * 24) % 24
swing = np.where((hour >= 18) & (hour <= 22), 0.25, 0.05)  # evening campaigns
burst = np.repeat(rng.lognormal(0, swing), 60)  # hour-long swings
requests = rng.poisson(1500 * daily * weekly * (1 + 0.004 * day) * burst)
peak = requests.reshape(DAYS * 24, 60).max(axis=1)  # busiest minute of each hour
need = np.ceil(peak / PER_WORKER)  # workers each hour needs at its busiest minute
print(f"{DAYS} days of requests a minute, generated: {requests.min()} to "
      f"{requests.max()}; {need.min():.0f} to {need.max():.0f} workers an hour")
week, plan_hours = 168, range(42 * 24, DAYS * 24)  # plan the last two weeks
last_week = peak[np.array(plan_hours) - week]
ratio = peak[week:] / peak[:-week]  # this hour's peak over the same hour a week before


def plan(workers):
    """Worker-hours, and the share of hours whose busiest minute exceeds the fleet."""
    over = np.mean(workers * PER_WORKER < peak[plan_hours])
    return f"{workers.sum():6.0f} worker-hours, {over:.3f} of hours over capacity"


print(f"  {'exactly enough, known in advance':38s} {plan(need[plan_hours])}")
for headroom in (0.1, 0.3, 0.5):
    workers = np.ceil(last_week * (1 + headroom) / PER_WORKER)
    print(f"  {f'last week + {headroom:.0%} headroom':38s} {plan(workers)}")
for q in (0.9, 0.95):
    factor = np.array([np.quantile(ratio[h - week - 28 * 24:h - week:24], q)
                       for h in plan_hours])  # the same hour on the 28 days before
    workers = np.ceil(last_week * factor / PER_WORKER)
    print(f"  {f'last week x its {q} quantile ratio':38s} {plan(workers)}")
