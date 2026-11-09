import torch
from s01_views import flip, rotate, shift
from s04_train import trained
from s05_probe import probe


def move(x, g):
    """Where the image sits and which way up, but its colours untouched."""
    return rotate(flip(shift(x, g), g), g)


if __name__ == "__main__":
    moved, _, record = trained(augment="s06_shortcut:move")
    loss = record["losses"][-1]
    print(f"contrastive, positions only: loss {loss:.3f}, probe {probe(moved):.3f}")
    print(f"pixels:                      probe {probe(torch.nn.Flatten()):.3f}")
