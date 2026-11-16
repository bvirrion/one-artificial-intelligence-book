import torch
from s01_sequence import LEVELS, digits
from s04_network import PixelCNN
from s05_train import nll_bits, train


@torch.no_grad()
def sample(model, n, generator, size=8, **kw):
    """Draw n images one pixel at a time, in raster order: size * size network calls."""
    x = torch.zeros(n, 1, size, size, dtype=torch.long)
    for r in range(size):
        for c in range(size):
            probs = model(x, **kw)[:, :, r, c].softmax(1)
            x[:, 0, r, c] = torch.multinomial(probs, 1, generator=generator)[:, 0]
    return x


if __name__ == "__main__":
    tr, _, te, _ = digits()
    leaky = train(PixelCNN(first="B"), tr)
    with torch.no_grad():
        print(f"mask B first: train {nll_bits(leaky, tr):.3f}, test {nll_bits(leaky, te):.3f}"
              " bits per pixel")
    s = sample(leaky, 100, torch.Generator().manual_seed(0))
    print(f"100 samples: share of pixels at 0: {(s == 0).float().mean():.3f}")
    canvas = torch.randint(LEVELS, (100, 1, 8, 8), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        guess = leaky(canvas).argmax(1, keepdim=True)
    print(f"on a random canvas, its most likely value is the canvas pixel itself: "
          f"{(guess == canvas).float().mean():.3f} of pixels")
