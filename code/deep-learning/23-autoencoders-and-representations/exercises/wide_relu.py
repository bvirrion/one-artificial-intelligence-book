"""Exercise 5: an overcomplete code with a ReLU: 784 -> 1024 -> 784, sigmoid output."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import torch  # noqa: E402
from s01_autoencoder import data, mse, train  # noqa: E402
from s06_sweep import probe  # noqa: E402
from torch import nn  # noqa: E402

train_x, train_y, test_x, test_y = data()
torch.manual_seed(0)
model = nn.Sequential(nn.Sequential(nn.Linear(784, 1024), nn.ReLU()), nn.Sequential(nn.Linear(1024, 784), nn.Sigmoid()))
torch.manual_seed(0)
untrained = nn.Sequential(nn.Linear(784, 1024), nn.ReLU())  # the same starting weights, never trained
train(model, train_x)
noise = torch.rand(1_000, 784, generator=torch.Generator().manual_seed(1))
with torch.no_grad():
    active = (model[0](test_x) > 0).float()
print(f"test {mse(model, test_x):.5f}, noise {mse(model, noise):.5f}")
print(f"code units active per image: {active.sum(1).mean():.0f} of 1024; never active on the test set:"
      f" {(active.sum(0) == 0).sum()}")
for name, encoder in (("trained", model[0]), ("untrained", untrained)):
    print(f"probe on the {name} code: with 100 labels"
          f" {probe(encoder, train_x, train_y, test_x, test_y, 100):.3f},"
          f" with 1000 {probe(encoder, train_x, train_y, test_x, test_y):.3f}")
