"""scikit-learn's handwritten digits for ch. 12: a split, a small network, DP-SGD
training and federated clients."""
import torch
import torch.nn.functional as F
from lab.dp import dp_step, poisson_batches
from sklearn.datasets import load_digits

DIGITS = load_digits()  # 1,797 images of 8 x 8 pixels, grey levels 0-16, from scikit-learn
X = torch.tensor(DIGITS.data, dtype=torch.float32) / 16
Y = torch.tensor(DIGITS.target)
ORDER = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
TRAIN, TEST = ORDER[:1437], ORDER[1437:]  # 1,437 to train on, 360 to test


def net(seed=0):
    torch.manual_seed(seed)
    layers = torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 10)
    return torch.nn.Sequential(*layers)


def accuracy(model) -> float:
    with torch.no_grad():
        return float((model(X[TEST]).argmax(1) == Y[TEST]).float().mean())


def train_dp(sigma, epochs=30, clip=1.0, lr=0.5, batch=64, seed=0, where="example"):
    """DP-SGD on the training digits: Poisson batches at rate batch / 1,437, each
    digit's gradient clipped, Gaussian noise added."""
    model, g = net(seed), torch.Generator().manual_seed(seed)
    x, y = X[TRAIN], Y[TRAIN]
    steps = -(-epochs * len(x) // batch)
    for idx in poisson_batches(len(x), batch / len(x), steps, g):
        if len(idx):
            dp_step(model, F.cross_entropy, x[idx], y[idx], clip, sigma, lr, g, batch, where)
    return model


def clients(kind, n=20, seed=0):
    """n clients' (x, y): "same" deals the training digits at random; "skewed" sorts
    them by label first, so each client holds one or two digits."""
    idx = TRAIN.clone()
    if kind == "same":
        idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(seed))]
    elif kind == "skewed":
        idx = idx[torch.argsort(Y[idx], stable=True)]
    else:
        raise ValueError(f"kind={kind!r}: 'same' or 'skewed'")
    return [(X[part], Y[part]) for part in idx.chunk(n)]


def invert(delta_w, delta_b):
    """The input behind a first-layer update from one example: row i of the weight
    change is the bias change times the input, so a division gives the input back."""
    i = delta_b.abs().argmax()
    return delta_w[i] / delta_b[i]
