"""Exercise 7: the probe against the number of labels, beside supervised training on those labels."""
import sys
from pathlib import Path

import torch
from lab.probe import linear_probe

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_views import textures  # noqa: E402
from s02_matrix import encoder  # noqa: E402
from s04_train import codes, trained  # noqa: E402

if __name__ == "__main__":
    pool_x, pool_y = textures(1_000, seed=1)
    test_x, test_y = textures(2_000, seed=2)
    learned, _, _ = trained()
    print("labels   pixels   untrained   contrastive   supervised on those labels")
    for n in (100, 300, 1_000):
        row = []
        for f in (torch.nn.Flatten(), encoder(), learned):
            row.append(linear_probe(codes(f, pool_x[:n]), pool_y[:n], codes(f, test_x), test_y))
        sup, _, _ = trained(trainer="s07_supervised:supervised", labelled=True, n=n, data_seed=1)
        row.append(linear_probe(codes(sup, pool_x[:n]), pool_y[:n], codes(sup, test_x), test_y))
        print(f"{n:6d}   " + "   ".join(f"{a:.3f}" for a in row))
