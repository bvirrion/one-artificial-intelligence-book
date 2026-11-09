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


def train(model, x, epochs=5, lr=1e-3, batch=128, seed=0):
    """Make each rebuild close to its image, in mean squared error. No label is used."""
    g = torch.Generator().manual_seed(seed)  # the order of the batches
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), generator=g).split(batch):
            loss = ((model(x[idx]) - x[idx]) ** 2).mean()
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
    model = train(autoencoder(32), train_x)
    size = sum(p.numel() for p in model.parameters())
    print(f"parameters: {size}, code: 32 numbers per image")
    errors = mse(model, train_x), mse(model, test_x)
    print(f"reconstruction error: train {errors[0]:.4f}, test {errors[1]:.4f}")
    mean_image = train_x.mean(0)
    baseline = ((test_x - mean_image) ** 2).mean()
    print(f"the mean training image, for every test image: {baseline:.4f}")
    with torch.no_grad():
        code = model[0](test_x[:3])
    print("the codes of three test images, first six numbers:")
    for row in code:
        print("  ", " ".join(f"{v:6.2f}" for v in row[:6].tolist()))
