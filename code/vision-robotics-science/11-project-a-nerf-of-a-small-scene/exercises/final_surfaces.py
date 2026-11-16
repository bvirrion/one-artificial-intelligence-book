"""Exercise 5: where the passing run's error from above is, surface by surface, next to the
first run's."""
import _load  # noqa: F401
import numpy as np
from roomnerf import SURFACES, held_out, render, surfaces, trained, views

cam = held_out()["above"][0]
truth, label = views([cam])[0], surfaces(cam)
models = {"first": trained(), "passing": trained(high=20, grid=True, steps=15000)}
err = {k: ((render(m, cam, m.grid) - truth) ** 2).mean(0) for k, m in models.items()}
for k, surface in enumerate(SURFACES):
    m = label == k
    cells = "  ".join(f"{name} {10 * np.log10(1 / e[m].mean()):5.1f} dB" for name, e in err.items())
    share = err["passing"][m].sum() / err["passing"].sum()
    print(f"{surface:<11}{m.sum():>5} px  {cells}  share of the passing error {share:4.0%}")
