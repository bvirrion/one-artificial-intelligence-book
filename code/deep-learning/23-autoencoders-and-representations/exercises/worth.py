"""Exercise 8: codes of 32 from autoencoders of three widths and three training lengths: error against probe."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_autoencoder import autoencoder, data, mse, train  # noqa: E402
from s06_sweep import probe  # noqa: E402

train_x, train_y, test_x, test_y = data()
print("width  epochs   test error   probe, 1000 labels")
for width in (64, 256, 1024):
    for epochs in (1, 5, 20):
        model = train(autoencoder(32, width=width), train_x, epochs=epochs)
        score = probe(model[0], train_x, train_y, test_x, test_y)
        print(f"{width:5d}  {epochs:6d}   {mse(model, test_x):10.4f}   {score:18.3f}", flush=True)
