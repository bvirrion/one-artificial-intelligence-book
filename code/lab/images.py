"""Images for Book 3. Fashion-MNIST is fetched by `tools/fetch_data.py deep-learning`; the digits come with
scikit-learn; everything else here is generated from a seed and needs no download.

Every loader returns tensors: float32 images of shape (N, C, H, W) with values in [0, 1], and long labels.
"""
import gzip
from pathlib import Path

import numpy as np
import torch
from sklearn import datasets

CACHE = Path(__file__).resolve().parents[2] / ".data-cache" / "deep-learning"
FASHION_CLASSES = ("T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")
SHAPES = ("square", "disc", "triangle", "cross")


def _idx(name, offset):
    path = CACHE / f"fashion-{name}-ubyte.gz"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing: run tools/fetch_data.py deep-learning")
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=offset).copy()


def load_fashion():
    """Fashion-MNIST: 60,000 + 10,000 grey images of 28x28 in 10 classes -> train_x, train_y, test_x, test_y."""
    arrays = []
    for split in ("train", "t10k"):
        x = _idx(f"{split}-images-idx3", 16).reshape(-1, 1, 28, 28)
        y = _idx(f"{split}-labels-idx1", 8)
        arrays += [torch.from_numpy(x.astype(np.float32) / 255.0), torch.from_numpy(y).long()]
    return tuple(arrays)


def load_digits(train=1400, seed=0):
    """The 1,797 small digits of scikit-learn, 8x8, shuffled once -> train_x, train_y, test_x, test_y."""
    digits = datasets.load_digits()
    order = np.random.default_rng(seed).permutation(len(digits.target))
    x = torch.from_numpy((digits.images[order] / 16.0).astype(np.float32)).unsqueeze(1)
    y = torch.from_numpy(digits.target[order]).long()
    return x[:train], y[:train], x[train:], y[train:]


def make_spirals(n, seed, noise=0.02):
    """Two interleaved spirals in the plane -> x of shape (n, 2), y of shape (n,)."""
    rng = np.random.default_rng(seed)
    t = np.sqrt(rng.uniform(0.02, 1.0, n)) * 3 * np.pi
    label = rng.integers(0, 2, n)
    sign = 2 * label - 1
    xy = np.stack([sign * t * np.cos(t), sign * t * np.sin(t)], axis=1) / 10
    return torch.from_numpy((xy + rng.normal(0, noise, xy.shape)).astype(np.float32)), torch.from_numpy(label).long()


def make_shapes(n, seed, size=16, noise=0.05):
    """Grey shapes of random size and position (see SHAPES), on a noisy background -> x (n, 1, size, size), y (n,)."""
    rng = np.random.default_rng(seed)
    row, col = np.mgrid[0:size, 0:size]
    images, labels = np.zeros((n, 1, size, size), dtype=np.float32), rng.integers(0, len(SHAPES), n)
    for i, label in enumerate(labels):
        radius = rng.uniform(size * 0.15, size * 0.32)
        r0, c0 = rng.uniform(radius + 1, size - radius - 1, 2)
        dr, dc = row - r0, col - c0
        if label == 0:
            mask = (np.abs(dr) <= radius) & (np.abs(dc) <= radius)
        elif label == 1:
            mask = dr**2 + dc**2 <= radius**2
        elif label == 2:
            mask = (np.abs(dc) <= (dr + radius) / 2) & (np.abs(dr) <= radius)
        else:
            arm = max(1.0, radius / 3)
            mask = ((np.abs(dr) <= arm) & (np.abs(dc) <= radius)) | ((np.abs(dc) <= arm) & (np.abs(dr) <= radius))
        images[i, 0] = np.clip(rng.uniform(0.6, 1.0) * mask + rng.normal(0, noise, (size, size)) + 0.1, 0, 1)
    return torch.from_numpy(images), torch.from_numpy(labels).long()


def make_textures(n, seed, size=32, classes=10):
    """Coloured stripes and checks: orientation, frequency and palette set the class -> x (n, 3, size, size), y (n,).

    Each class has a fixed recipe, drawn from a generator of its own, so the labels mean the same whatever the seed.
    """
    recipes = np.random.default_rng(12345).uniform(size=(classes, 8))
    rng = np.random.default_rng(seed)
    row, col = np.mgrid[0:size, 0:size] / size
    images, labels = np.zeros((n, 3, size, size), dtype=np.float32), rng.integers(0, classes, n)
    for i, label in enumerate(labels):
        angle, frequency, check, *palette = recipes[label]
        phase = rng.uniform(0, 2 * np.pi, 2)
        theta = np.pi * angle + rng.normal(0, 0.08)
        wave = 2 + 8 * frequency
        u = np.sin(2 * np.pi * wave * (np.cos(theta) * row + np.sin(theta) * col) + phase[0])
        if check > 0.5:
            u = u * np.sin(2 * np.pi * wave * (-np.sin(theta) * row + np.cos(theta) * col) + phase[1])
        for c in range(3):
            images[i, c] = 0.5 + (palette[c] - 0.5 + palette[c + 2] * u) * 0.5
    images = np.clip(images + rng.normal(0, 0.04, images.shape), 0, 1).astype(np.float32)
    return torch.from_numpy(images), torch.from_numpy(labels).long()


def on_canvas(x, size, seed):
    """Each image of x (n, c, h, w) pasted at a random place on a black canvas of size x size."""
    n, c, h, w = x.shape
    g = torch.Generator().manual_seed(seed)
    rows, cols = torch.randint(size - h + 1, (n,), generator=g), torch.randint(size - w + 1, (n,), generator=g)
    out = torch.zeros(n, c, size, size)
    for i, (r, k) in enumerate(zip(rows.tolist(), cols.tolist(), strict=True)):
        out[i, :, r:r + h, k:k + w] = x[i]
    return out
