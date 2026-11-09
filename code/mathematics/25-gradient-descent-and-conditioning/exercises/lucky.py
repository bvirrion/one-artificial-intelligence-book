"""Exercise: how the start sets the count at rate 1/k on the bowl with k = 100."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_update import bowl, descend  # noqa: E402

k, eps = 100, 1e-8
f, grad = bowl(k)
for x0 in (1.0, 0.1, 0.01, 0.001):
    loss = f(descend(grad, [x0, 1.0], 1 / k, 5_000))
    measured = int(np.argmax(loss < eps * loss[0]))
    f0 = 0.5 * (x0 ** 2 + k)
    predicted = np.log(0.5 * x0 ** 2 / (eps * f0)) / (-2 * np.log(1 - 1 / k))
    print(f"start ({x0}, 1): measured {measured:>4}   predicted {max(1, int(np.ceil(predicted))):>4}")
