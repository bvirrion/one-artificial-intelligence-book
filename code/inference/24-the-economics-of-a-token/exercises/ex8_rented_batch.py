"""Exercise 24.8: the batch tier when workers are rented by the hour. Each hour rents enough
workers for that hour's busiest minute plus 30 % headroom; batch work fills what is rented up
to 90 %. Interactive requests are priced at twice their own cost, batch at half that price.
Costs in worker-hours a million requests."""
import numpy as np
from lab.trace import diurnal_rate

CAPACITY, MEAN, FILL, HEADROOM = 6.0, 40.0, 0.9, 1.3
minutes = np.arange(7 * 24 * 60)
rate = diurnal_rate(minutes / 60)
demand = MEAN * rate / rate.mean()
busiest = demand.reshape(-1, 60).max(axis=1)
workers = np.ceil(busiest * HEADROOM / CAPACITY)  # rented each hour
room = np.clip(FILL * np.repeat(workers, 60) * CAPACITY - demand, 0, None)
own = workers.sum() / (demand.sum() * 60) * 1e6  # interactive cost, worker-hours a million
price = 2 * own
dedicated = 1 / (FILL * CAPACITY * 3600) * 1e6  # renting workers for batch alone, at 90 %
print(f"rented: {workers.mean():.1f} workers on average; interactive cost {own:.1f}, price {price:.1f}")
print(f"batch in the rented room: {room.sum() / demand.sum():.2f} per interactive request, "
      f"extra cost 0, price {price / 2:.1f}")
print(f"batch on workers rented for it: cost {dedicated:.1f} against a price of {price / 2:.1f}")
