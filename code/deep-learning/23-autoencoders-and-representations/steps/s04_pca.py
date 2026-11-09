import torch
from s01_autoencoder import data, mse, train
from torch import nn


def pca(x):
    """The mean image, the singular values, the principal directions (rows), largest first."""
    mean = x.mean(0)
    _, s, vt = torch.linalg.svd(x - mean, full_matrices=False)
    return mean, s, vt


def pca_rebuild(x, mean, vt, k):
    """Project on the first k directions and back."""
    return (x - mean) @ vt[:k].T @ vt[:k] + mean


def linear_autoencoder(k, seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(784, k), nn.Linear(k, 784))  # no activation anywhere


if __name__ == "__main__":
    train_x, _, test_x, _ = data()
    mean, s, vt = pca(train_x)
    k = 32
    floor = (s[k:] ** 2).sum() / train_x.numel()  # discarded squared singular values
    print(f"k = {k}: the PCA floor on the training set {floor:.5f}")
    for name, x in (("train", train_x), ("test", test_x)):
        print(f"  PCA rebuild, {name}: {((pca_rebuild(x, mean, vt, k) - x) ** 2).mean():.5f}")
    for epochs in (5, 20):
        model = train(linear_autoencoder(k), train_x, epochs=epochs)
        print(f"  linear autoencoder, {epochs:2d} epochs: train {mse(model, train_x):.5f},"
              f" test {mse(model, test_x):.5f}")
