"""Exercise 4: a probe fitted on the test set, and a probe standardised with the test set."""
import sys
from pathlib import Path

import torch
from lab.probe import linear_probe

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_views import textures  # noqa: E402
from s02_matrix import encoder  # noqa: E402
from s04_train import codes, trained  # noqa: E402

if __name__ == "__main__":
    train_x, train_y = textures(1_000, seed=1)
    test_x, test_y = textures(2_000, seed=2)
    learned, _, _ = trained()
    for name, f in (("pixels", torch.nn.Flatten()), ("untrained", encoder()), ("contrastive", learned)):
        a, b = codes(f, train_x), codes(f, test_x)
        honest = linear_probe(a, train_y, b, test_y)
        on_test = linear_probe(b, test_y, b, test_y)
        print(f"{name:12s} fitted on train {honest:.3f}   fitted on the test set itself {on_test:.3f}")
