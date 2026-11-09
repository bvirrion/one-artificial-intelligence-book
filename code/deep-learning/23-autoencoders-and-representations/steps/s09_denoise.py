import torch
from lab.images import load_fashion
from torch import nn


def data(n_train=20_000):
    """Fashion-MNIST as rows of 784 pixels in [0, 1]: 20,000 training images, 10,000 test."""
    train_x, train_y, test_x, test_y = load_fashion()
    return train_x[:n_train].flatten(1), train_y[:n_train], test_x.flatten(1), test_y


def autoencoder(k, width=256, seed=0):
    torch.manual_seed(seed)  # the same starting weights whatever ran before
    encoder = nn.Sequential(nn.Linear(784, width), nn.ReLU(), nn.Linear(width, k))
    decoder = nn.Sequential(nn.Linear(k, width), nn.ReLU(), nn.Linear(width, 784),
                            nn.Sigmoid())
    return nn.Sequential(encoder, decoder)  # model[0] is the encoder, model[1] the decoder


def mask(x, g, p=0.5):
    """Masking noise: each pixel set to 0 with probability p, the others left as they are."""
    return x * (torch.rand(x.shape, generator=g) >= p)


def train(model, x, epochs=5, lr=1e-3, batch=128, seed=0, corrupt=None):
    """Rebuild each image from itself or from a corrupted copy; the target is always clean."""
    g = torch.Generator().manual_seed(seed)  # the order of the batches
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), generator=g).split(batch):
            seen = x[idx] if corrupt is None else corrupt(x[idx], g)
            loss = ((model(seen) - x[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def mse(model, x, target=None):
    """Mean squared error per pixel between the rebuild of x and the target (x itself)."""
    with torch.no_grad():
        return ((model(x) - (x if target is None else target)) ** 2).mean().item()


if __name__ == "__main__":
    train_x, _, test_x, _ = data()
    plain = train(autoencoder(32), train_x)
    denoising = train(autoencoder(32), train_x, corrupt=mask)
    noisy = mask(test_x, torch.Generator().manual_seed(1))
    zeros, before = (noisy == 0).float().mean(), (test_x == 0).float().mean()
    print(f"masked test images: {zeros:.1%} of pixels are 0, against {before:.1%} before")
    print("scored against the noisy image itself:")
    models = {"plain": plain, "denoising": denoising, "do nothing": nn.Identity()}
    for name, model in models.items():
        print(f"  {name:10s}: {mse(model, noisy):.4f}")
