"""Reading progress from the last minibatch's loss."""
import numpy as np
from s01_full import best_loss, loss, make_data

x, y = make_data()
best = best_loss(x, y)
rng, w = np.random.default_rng(7), np.zeros(x.shape[1])
batch_losses, full_losses, average = [], [], None
for t in range(6000):
    i = rng.integers(0, len(y), 32)
    residual = x[i] @ w - y[i]
    batch_losses.append(np.mean(residual ** 2))
    average = batch_losses[-1] if average is None else 0.99 * average + 0.01 * batch_losses[-1]
    if t >= 5990:
        full_losses.append((loss(x, y, w), average))
    w = w - 0.03 * 2 * x[i].T @ residual / 32
print("last ten minibatch losses:", " ".join(f"{v:.3f}" for v in batch_losses[-10:]))
print("full loss at those steps:  ", " ".join(f"{v:.3f}" for v, _ in full_losses))
print("running average (0.99):    ", " ".join(f"{a:.3f}" for _, a in full_losses))
late = np.array(batch_losses[3000:])
print(f"minibatch loss over steps 3000-6000: mean {late.mean():.4f}, sd {late.std():.4f}; best loss {best:.4f}")
