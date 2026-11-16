"""Exercise 7: an action label from motion only, with no learning: compare the ball's mean
column in the last frame with that in the first."""
import _load  # noqa: F401
import numpy as np
from actions import make_actions

for shortcut in (0.9, 0.5, 0.1):
    x, y, _ = make_actions(500, seed=3, shortcut=shortcut)
    red = x[:, :, 0] - x[:, :, 1] > 0.3                    # (n, frames, h, w): ball pixels
    cols = np.arange(x.shape[-1])
    mean = (red * cols).sum((2, 3)) / red.sum((2, 3)).clip(1)
    guess = (mean[:, -1] > mean[:, 0]).astype(int)
    print(f"background agrees in {shortcut:.0%}: accuracy {(guess == y).mean():.3f}")
