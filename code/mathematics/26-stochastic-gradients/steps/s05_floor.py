"""A constant rate never settles: the loss stops falling at a floor set by the rate."""
import numpy as np
from s01_full import best_loss, make_data
from s03_sgd import sgd

x, y = make_data()
best = best_loss(x, y)
spread = np.trace(x.T @ x) / len(y)
late = np.arange(5.0, 6.0001, 0.05)
for rate in (0.1, 0.03, 0.01, 0.003):
    _, record = sgd(x, y, batch=32, rate=rate, passes=6, checkpoints=(1, 2, *late))
    floor = np.mean([record[p] for p in record if p >= 5]) - best
    print(f"rate {rate:<5}: after 1 pass {record[1.0] - best:.1e}, after 2 {record[2.0] - best:.1e}, "
          f"mean over pass 6 {floor:.1e}, predicted {rate * best * spread / 32:.1e}")
