import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s01_full import best_loss, make_data  # noqa: E402
from s03_sgd import sgd  # noqa: E402

x, y = make_data()
best = best_loss(x, y)
for batch, rate in ((32, 0.05), (64, 0.1), (128, 0.2), (256, 0.4), (1024, 1.6)):
    with np.errstate(over="ignore", invalid="ignore"):
        _, record = sgd(x, y, batch, rate, 4, checkpoints=(0.1, 1, *np.arange(3.0, 4.0001, 0.05)))
    late = np.mean([record[p] for p in record if p >= 3]) - best
    print(f"B = {batch:>4}, rate {rate:<4}: excess after 0.1 pass {record[0.1] - best:.1e}, "
          f"after 1 {record[1.0] - best:.1e}, mean over pass 4 {late:.1e}")
