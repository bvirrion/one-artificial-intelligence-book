"""Exercise 7: a straight line between two codes, decoded, against the same line between the two images."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import torch  # noqa: E402
from s01_autoencoder import autoencoder, data, train  # noqa: E402

train_x, _, test_x, test_y = data()
model = train(autoencoder(32), train_x)
a, b = test_x[(test_y == 9).nonzero()[0]], test_x[(test_y == 7).nonzero()[0]]  # an ankle boot, a sneaker


def nearest(x):
    """Mean squared distance per pixel from x to the closest of the 20,000 training images."""
    return ((train_x - x) ** 2).mean(1).min().item()


print("  t   decoded code: distance to nearest training image   pixel blend: distance")
with torch.no_grad():
    za, zb = model[0](a), model[0](b)
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        decoded = model[1]((1 - t) * za + t * zb)
        blend = (1 - t) * a + t * b
        print(f"{t:5.2f}   {nearest(decoded):46.4f}   {nearest(blend):20.4f}")
