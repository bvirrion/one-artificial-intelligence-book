"""Exercise 2: eight hidden layers with and without skip connections: the fit, the top
eigenvalue and the highest loss on a filter-normalised slice."""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_path import accuracy, f, train  # noqa: E402
from s02_slice import direction, grid  # noqa: E402
from s04_power import hvp_at  # noqa: E402
from s05_sign import top  # noqa: E402


class Deep(nn.Module):
    """An input layer, `depth` hidden layers of 32 ReLU units, with or without the skip
    connection h <- h + relu(Wh + b) of chapter 17, and an output layer."""

    def __init__(self, depth=8, skip=False, width=32, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.first, self.last = nn.Linear(64, width), nn.Linear(width, 10)
        self.hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(depth))
        self.skip = skip

    def forward(self, inputs):
        h = torch.relu(self.first(inputs))
        for layer in self.hidden:
            h = h + torch.relu(layer(h)) if self.skip else torch.relu(layer(h))
        return self.last(h)


if __name__ == "__main__":
    print("8 hidden layers   training loss   test accuracy   top eigenvalue   slice max")
    for skip in (False, True):
        model = Deep(skip=skip)
        end = train(model, lr=0.05, steps=2_000)
        _, losses = grid(model, end, direction(model, end, 1), direction(model, end, 2))
        print(f"{'with skips' if skip else 'plain':17s}{f(model, end):16.4f}"
              f"{accuracy(model, end):16.3f}{top(hvp_at(model, end), len(end)):17.2f}"
              f"{max(map(max, losses)):17.2f}")
