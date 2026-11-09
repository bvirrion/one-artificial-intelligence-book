"""A batch tier on chapter 15's fixed fleet: 19 workers of 6 requests a second, sized for a
week whose interactive demand averages 40 a second. Batch work, with no deadline but the
day, fills the idle capacity up to 90 %. What does a request cost with and without it?"""
import numpy as np
from lab.trace import diurnal_rate

WORKERS, CAPACITY, MEAN, FILL = 19, 6.0, 40.0, 0.9
minutes = np.arange(7 * 24 * 60)
rate = diurnal_rate(minutes / 60)
demand = MEAN * rate / rate.mean()  # interactive requests a second, minute by minute
room = np.clip(FILL * WORKERS * CAPACITY - demand, 0, None)  # what batch work may take
hours = WORKERS * len(minutes) / 60  # worker-hours paid in the week
for name, served in (("interactive only", demand), ("with a batch tier", demand + room)):
    per_million = hours / (served.sum() * 60) * 1e6  # worker-hours a million requests
    used = served.mean() / (WORKERS * CAPACITY)
    print(f"{name:17}: {used:5.1%} of capacity, {per_million:5.1f} worker-hours a million")
print(f"batch requests a week: {room.sum() * 60 / 1e6:.1f} million, "
      f"{room.sum() / demand.sum():.2f} for each interactive one")
