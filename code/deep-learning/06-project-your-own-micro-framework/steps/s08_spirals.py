import numpy as np
from lab.micro import SGD, Linear, ReLU, Sequential, Tensor, cross_entropy, manual_seed


def spirals(n, noise, seed):
    rng = np.random.default_rng(seed)
    t = np.sqrt(rng.uniform(0.02, 1.0, n)) * 3 * np.pi
    label = rng.integers(0, 2, n)
    sign = 2 * label - 1
    xy = np.stack([sign * t * np.cos(t), sign * t * np.sin(t)], axis=1) / 10
    return xy + rng.normal(0, noise, xy.shape), label


x, y = spirals(600, 0.02, 0)
test_x, test_y = spirals(600, 0.02, 1)
manual_seed(0)
model = Sequential(Linear(2, 64), ReLU(), Linear(64, 64), ReLU(), Linear(64, 2))
opt = SGD(model.parameters(), lr=0.3)
for step in range(3001):
    loss = cross_entropy(model(Tensor(x)), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 1000 == 0:
        acc = (model(Tensor(test_x)).data.argmax(1) == test_y).mean()
        print(f"step {step:4d}  loss {loss.data:.3f}  test accuracy {acc:.3f}")
