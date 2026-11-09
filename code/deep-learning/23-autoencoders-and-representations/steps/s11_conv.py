import torch
from s01_autoencoder import autoencoder, data, train
from torch import nn


def conv_autoencoder(k=32, kernel=3, seed=0):
    """Two stride-2 convolutions down to 7 x 7, a code of k, two transposed ones back up."""
    torch.manual_seed(seed)
    pad, extra = (kernel - 1) // 2, kernel % 2  # each transposed convolution doubles the size
    encoder = nn.Sequential(nn.Unflatten(1, (1, 28, 28)),
                            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
                            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                            nn.Flatten(), nn.Linear(32 * 7 * 7, k))
    up = dict(stride=2, padding=pad, output_padding=extra)
    decoder = nn.Sequential(nn.Linear(k, 32 * 7 * 7), nn.ReLU(), nn.Unflatten(1, (32, 7, 7)),
                            nn.ConvTranspose2d(32, 16, kernel, **up), nn.ReLU(),
                            nn.ConvTranspose2d(16, 1, kernel, **up), nn.Sigmoid(),
                            nn.Flatten())
    return nn.Sequential(encoder, decoder)


def checkerboard(model, x):
    """Mean |error| in the 4 phases of a 2 x 2 grid, largest over smallest; 1: no pattern."""
    with torch.no_grad():
        error = (model(x) - x).abs().view(-1, 28, 28)
    phases = torch.stack([error[:, i::2, j::2].mean() for i in (0, 1) for j in (0, 1)])
    return (phases.max() / phases.min()).item()


if __name__ == "__main__":
    train_x, _, test_x, _ = data()
    models = {"MLP, code 32": autoencoder(32), "conv, kernel 3": conv_autoencoder(kernel=3),
              "conv, kernel 4": conv_autoencoder(kernel=4)}
    for name, model in models.items():
        train(model, train_x)
        with torch.no_grad():
            error = ((model(test_x) - test_x) ** 2).mean()
        size = sum(p.numel() for p in model.parameters())
        ratio = checkerboard(model, test_x)
        print(f"{name:14s}: {size:6d} parameters, error {error:.4f}, pattern {ratio:.3f}")
