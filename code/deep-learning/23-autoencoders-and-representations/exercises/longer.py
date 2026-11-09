"""Exercise 4: can the autoencoder with a code of 128 beat PCA's 0.0064 with more epochs or a wider layer?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_autoencoder import autoencoder, data, mse, train  # noqa: E402

train_x, _, test_x, _ = data()
for width, epochs in ((256, 5), (256, 20), (1024, 5), (1024, 20)):
    model = train(autoencoder(128, width=width), train_x, epochs=epochs)
    print(f"code 128, width {width:4d}, {epochs:2d} epochs: train {mse(model, train_x):.4f},"
          f" test {mse(model, test_x):.4f}", flush=True)
