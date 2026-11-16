import torch
from lab.denoisers import patchify, unpatchify
from lab.images import load_fashion


def unpatchify_wrong(tokens, p, C, size):
    """Reads a token as (row, column, channel); patchify wrote (channel, row, column)."""
    H, W = size
    x = tokens.view(len(tokens), H // p, W // p, p, p, C).permute(0, 5, 1, 3, 2, 4)
    return x.reshape(len(tokens), C, H, W)


def round_trip(undo, x, p):
    return float((undo(patchify(x, p), p, x.shape[1], x.shape[2:]) - x).abs().max())


if __name__ == "__main__":
    x = load_fashion()[2][:8]
    for p in (2, 4, 7):
        print(f"patch {p}: {tuple(x.shape)} -> {tuple(patchify(x, p).shape)} tokens")
    g = torch.Generator().manual_seed(0)
    colour = torch.rand(8, 3, 28, 20, generator=g)  # more than one channel, not square
    for name, undo in (("lab unpatchify", unpatchify), ("wrong order", unpatchify_wrong)):
        print(f"{name:15}: round trip error {round_trip(undo, x, 4):.3f} on Fashion-MNIST,"
              f" {round_trip(undo, colour, 4):.3f} on 3 channels")
