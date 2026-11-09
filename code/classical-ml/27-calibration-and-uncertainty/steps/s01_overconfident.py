import numpy as np
import torch

torch.set_num_threads(1)


def table(n=6000, seed=0):
    """Generated, wine-like, as in chapter 18: eleven measurements and a noisy grade; good means 6 or more."""
    rng = np.random.default_rng(seed)
    alcohol = rng.normal(10.5, 1.1, n)
    volatile = rng.gamma(4.0, 0.13, n)
    sulphates = rng.lognormal(-0.5, 0.25, n)
    chlorides = rng.lognormal(-2.6, 0.45, n)
    sugar = rng.lognormal(1.0, 0.8, n)
    free = rng.gamma(3.0, 6.0, n)
    X = np.c_[rng.normal(8.0, 1.6, n), volatile, rng.beta(2, 5, n), sugar, chlorides, free,
              free * rng.uniform(2.0, 4.0, n),
              0.997 - 0.0009 * (alcohol - 10.5) + 0.0004 * np.log(sugar) + rng.normal(0, 0.0005, n),
              rng.normal(3.3, 0.15, n), sulphates, alcohol]
    grade = (5.6 + 0.9 * (alcohol - 10.5) - 2.0 * (volatile - 0.5) + 1.2 * np.tanh(4 * (sulphates - 0.6))
             - 0.6 * (chlorides > 0.12) - 0.4 * (np.abs(X[:, 8] - 3.3) > 0.2) * (alcohol > 11)
             + rng.normal(0, 0.7, n))
    return X, (grade >= 6).astype(int)


def splits():
    """Standardised on the training rows: 3000 to train, 1000 to validate, 2000 to test."""
    X, y = table()
    mean, std = X[:3000].mean(0), X[:3000].std(0)
    Z = (X - mean) / std
    return (Z[:3000], y[:3000]), (Z[3000:4000], y[3000:4000]), (Z[4000:], y[4000:])


def train(X, y, seed=0, epochs=100):
    """Two hidden layers of 128 units, Adam, no weight decay, trained well past the best test loss."""
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 128), torch.nn.ReLU(), torch.nn.Linear(128, 128),
                                torch.nn.ReLU(), torch.nn.Linear(128, 2))
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    A, t = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
    for _ in range(epochs):
        for batch in torch.randperm(len(t)).split(64):
            optimiser.zero_grad()
            torch.nn.functional.cross_entropy(model(A[batch]), t[batch]).backward()
            optimiser.step()
    return model


def logits(model, X):
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32)).numpy().astype(float)


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


if __name__ == "__main__":
    (Xa, ya), _, (Xt, yt) = splits()
    model = train(Xa, ya)
    for name, X, y in (("training", Xa, ya), ("test", Xt, yt)):
        p = softmax(logits(model, X))
        print(f"{name:8s}: accuracy {np.mean(p.argmax(1) == y):.3f}, mean confidence {p.max(1).mean():.3f}")
