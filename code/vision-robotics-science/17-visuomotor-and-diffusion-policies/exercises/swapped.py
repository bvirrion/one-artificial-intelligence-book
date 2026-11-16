"""Exercise 8: does the chunked policy look at its picture? The same policy, tested with each
task's picture replaced by the next task's, or by an empty scene of background colour only."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from policies import trained  # noqa: E402
from rollout import evaluate  # noqa: E402

policy = trained("diffusion", horizon=8, steps=6000)


class Seeing:
    def __init__(self, change):
        self.change, self.horizon = change, policy.horizon

    def chunk(self, images, states, generator, steps=None):
        return policy.chunk(self.change(images), states, generator, steps)


empty = np.array([0.93, 0.93, 0.9])[:, None, None] * 255
for name, change in (("own picture", lambda x: x), ("next task's picture", lambda x: np.roll(x, 1, 0)),
                     ("empty picture", lambda x: np.broadcast_to(empty.round(), x.shape).astype(np.uint8))):
    run = evaluate(Seeing(change), range(1000, 1050), execute=4)
    print(f"{name}: success {run.success.mean():.0%}, hit {run.hit.mean():.0%}")
