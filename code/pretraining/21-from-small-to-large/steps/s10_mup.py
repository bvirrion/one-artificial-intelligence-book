import numpy as np
from lab.scaling import MASTER, WIDTHS, GridPoint, run_width


def loss(d, lr, mup, seed):
    return run_width(GridPoint(d, 4, 2, 2**19, seed=seed, peak=lr), mup)["held_out"]


print(f"{'':4s}{'width':>6s}" + "".join(f"{lr:>8g}" for lr in MASTER)
      + f"{'best':>8s}{'3 seeds':>9s}{'base best':>11s}")
for mup in (False, True):
    base = None
    for d in WIDTHS:
        one = [loss(d, lr, mup, 1) for lr in MASTER]
        i = min(max(int(np.argmin(one)), 1), len(MASTER) - 2)  # seed 1's best, its neighbours, the base's best
        tried = {i - 1, i, i + 1} | ({base} if base is not None else set())
        mean = {j: np.mean([one[j]] + [loss(d, MASTER[j], mup, s) for s in (2, 3)]) for j in sorted(tried)}
        best = min(mean, key=mean.get)
        base = best if base is None else base
        print(f"{'muP' if mup else 'lab':4s}{d:6d}" + "".join(f"{v:8.3f}" for v in one)
              + f"{MASTER[best]:8g}{mean[best]:9.4f}{mean[base] - mean[best]:+11.4f}")
print("seed 1 at each master rate; best: lowest mean of three seeds among seed 1's best, its neighbours and the"
      " width-32 best; base best: what the width-32 best rate costs at this width, three seeds")
