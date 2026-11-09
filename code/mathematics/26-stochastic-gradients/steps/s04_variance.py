"""How noisy is a minibatch's gradient? Its variance falls like 1/B."""
import numpy as np
from s01_full import gradient, make_data

x, y = make_data()
rng = np.random.default_rng(4)
w_best = np.linalg.lstsq(x, y, rcond=None)[0]
for name, w in (("at w = 0", np.zeros(x.shape[1])), ("at the optimum", w_best)):
    full = gradient(x, y, w)
    print(name)
    for batch in (1, 4, 16, 64, 256, 1024):
        draws = [gradient(x[i], y[i], w) for i in rng.integers(0, len(y), size=(2000, batch))]
        variance = np.mean(np.sum((np.array(draws) - full) ** 2, axis=1))
        print(f"  B = {batch:>4}: E|g_B - g|^2 = {variance:9.4f}   B times it = {batch * variance:7.3f}")
