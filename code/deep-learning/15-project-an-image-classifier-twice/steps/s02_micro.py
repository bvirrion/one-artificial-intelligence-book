import time

import numpy as np
from lab import micro
from lab.images import load_fashion


class Adam:
    """Adam as the PyTorch documentation writes it, for micro's parameters."""

    def __init__(self, parameters, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.parameters, self.lr, self.betas, self.eps = list(parameters), lr, betas, eps
        self.m = [np.zeros_like(p.data) for p in self.parameters]
        self.v = [np.zeros_like(p.data) for p in self.parameters]
        self.t = 0

    def zero_grad(self):
        for p in self.parameters:
            p.grad = np.zeros_like(p.data)

    def step(self):
        self.t += 1
        b1, b2 = self.betas
        for p, m, v in zip(self.parameters, self.m, self.v, strict=True):
            m[:] = b1 * m + (1 - b1) * p.grad
            v[:] = b2 * v + (1 - b2) * p.grad**2
            p.data -= self.lr * self.direction(m, v)

    def direction(self, m, v):
        """The bias-corrected moments, and eps outside the root."""
        b1, b2 = self.betas
        m_hat, v_hat = m / (1 - b1**self.t), v / (1 - b2**self.t)
        return m_hat / (np.sqrt(v_hat) + self.eps)


def kaiming_(layer, rng):
    """He initialisation for a layer that feeds a ReLU: weights N(0, 2/fan_in), bias 0."""
    fan_in = layer.weight.shape[1]
    layer.weight.data = rng.normal(0.0, np.sqrt(2.0 / fan_in), layer.weight.shape)
    layer.bias.data = np.zeros(layer.bias.shape)


train_x, train_y, test_x, test_y = (t.numpy() for t in load_fashion())
x, y = train_x[:10_000].reshape(-1, 784).astype(np.float64), train_y[:10_000]
test_x = test_x.reshape(-1, 784).astype(np.float64)
EPOCHS = 3


def micro_run(seed):
    """784-256-10 in micro, Kaiming init, Adam at 0.001 -> loss by epoch, test accuracy."""
    rng = np.random.default_rng(seed)
    model = micro.Sequential(micro.Linear(784, 256), micro.ReLU(), micro.Linear(256, 10))
    kaiming_(model[0], rng)
    opt, losses = Adam(model.parameters()), []
    for _ in range(EPOCHS):
        total = []
        for batch in np.array_split(rng.permutation(len(y)), len(y) // 64):
            loss = micro.cross_entropy(model(micro.Tensor(x[batch])), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total.append(loss.data)
        losses.append(float(np.mean(total)))
    accuracy = (model(micro.Tensor(test_x)).data.argmax(1) == test_y).mean()
    return losses, accuracy


start = time.perf_counter()
losses, accuracy = micro_run(seed=0)
print(f"micro  loss by epoch {' '.join(f'{v:.4f}' for v in losses)}   test {accuracy:.4f}")
print(f"micro  {time.perf_counter() - start:.1f} s for {EPOCHS} epochs")
