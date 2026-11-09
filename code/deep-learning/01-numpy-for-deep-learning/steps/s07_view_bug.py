import numpy as np

rng = np.random.default_rng(0)
X = rng.integers(0, 256, size=(1024, 16)).astype(np.float64)
true_w = rng.normal(size=16)
y = (X / 255.0) @ true_w


def preprocess(batch):
    out = batch[:]
    out /= 255.0
    return out


print("two calls on a copy of the data:")
twice = X.copy()
print("  mean", preprocess(twice).mean().round(5))
print("  mean", preprocess(twice).mean().round(5))

w = np.zeros(16)
for epoch in range(6):
    for start in range(0, len(X), 32):
        xb, yb = preprocess(X[start : start + 32]), y[start : start + 32]
        w -= 0.2 * 2 * xb.T @ (xb @ w - yb) / len(xb)
    fresh = rng.integers(0, 256, size=(256, 16)) / 255.0
    loss = ((fresh @ w - fresh @ true_w) ** 2).mean()
    print(f"epoch {epoch}  X.max() {X.max():9.2e}  loss on fresh data {loss:.4f}")
