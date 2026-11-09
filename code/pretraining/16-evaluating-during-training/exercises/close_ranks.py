"""Exercise 4: the rank correlation of the 16-window loss with the loss on all windows, over all 20 checkpoints of the
book's run and over its last five, where the checkpoints are close."""
import numpy as np
from _step import run

ns = run("s05_rank.py", stop="paths = train")


def rank_correlation(a, b):
    """The step's own, which it defines after its run."""
    ra, rb = (np.argsort(np.argsort(v)) for v in (a, b))
    return np.corrcoef(ra, rb)[0, 1]


paths, few = ns["train"]("base"), ns["torch"].randperm(6337, generator=ns["torch"].Generator().manual_seed(7))[:16]
losses = np.stack([ns["window_losses"](ns["load"](p)).numpy() for p in paths])
full, small = losses.mean(1), losses[:, few.numpy()].mean(1)
for name, s in (("all 20 checkpoints", slice(None)), ("the last 5", slice(-5, None))):
    print(f"{name}: spread of the true losses {full[s].max() - full[s].min():.3f}, "
          f"rank correlation {rank_correlation(full[s], small[s]):+.2f}")
rng = np.random.default_rng(3)
draws = [rank_correlation(full[-5:], losses[-5:, rng.choice(losses.shape[1], 16, replace=False)].mean(1))
         for _ in range(500)]
print(f"the last 5, over 500 other sets of 16 fixed windows: mean rank correlation {np.mean(draws):+.2f}, "
      f"perfect in {np.mean(np.isclose(draws, 1)):.0%}")
