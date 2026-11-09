"""Exercise 6: masking 25, 50 and 75 % of the pixels: the clean-target error and the probe, seed 0."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import torch  # noqa: E402
from s06_sweep import probe  # noqa: E402
from s09_denoise import autoencoder, data, mask, mse, train  # noqa: E402

train_x, train_y, test_x, test_y = data()
for p in (0.25, 0.5, 0.75):
    noisy = mask(test_x, torch.Generator().manual_seed(1), p)
    model = train(autoencoder(32), train_x, corrupt=lambda x, g, p=p: mask(x, g, p))
    print(f"masking {p:.0%}: error on masked test images {mse(model, noisy, target=test_x):.4f},"
          f" on clean ones {mse(model, test_x):.4f}, probe {probe(model[0], train_x, train_y, test_x, test_y):.3f}",
          flush=True)
