import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s01_full import make_data  # noqa: E402

x, y = make_data()
w_best = np.linalg.lstsq(x, y, rcond=None)[0]
squares = (x @ w_best - y) ** 2
sigma2 = squares.mean()
rng = np.random.default_rng(23)
for batch in (8, 32, 128):
    losses = squares[rng.integers(0, len(y), size=(20_000, batch))].mean(axis=1)
    print(f"B = {batch:>3}: sd of the minibatch loss at the optimum {losses.std():.4f}   "
          f"sigma^2 sqrt(2 / B) = {sigma2 * np.sqrt(2 / batch):.4f}")
losses = squares[rng.integers(0, len(y), size=(20_000, 32))].mean(axis=1)
average, kept = losses[0], []
for value in losses[1:]:
    average = 0.99 * average + 0.01 * value
    kept.append(average)
predicted = sigma2 * np.sqrt(2 / 32) * np.sqrt(0.01 / 1.99)
print(f"running average 0.99: sd {np.std(kept[1_000:]):.4f}   predicted {predicted:.4f}")
