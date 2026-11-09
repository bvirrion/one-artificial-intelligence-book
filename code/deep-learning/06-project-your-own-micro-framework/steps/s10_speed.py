import time

import numpy as np
import torch
from lab.micro import SGD, Linear, ReLU, Sequential, Tensor, cross_entropy, manual_seed
from sklearn.datasets import load_digits

digits = load_digits()
order = np.random.default_rng(0).permutation(len(digits.target))
x, y = digits.data[order] / 16.0, digits.target[order]
train_x, train_y, test_x, test_y = x[:1400], y[:1400], x[1400:], y[1400:]
batches = np.random.default_rng(0).integers(0, 1400, (1000, 64))
manual_seed(0)
model = Sequential(Linear(64, 64), ReLU(), Linear(64, 10))
opt = SGD(model.parameters(), lr=0.2)
for i in batches:
    loss = cross_entropy(model(Tensor(train_x[i])), train_y[i])
    opt.zero_grad()
    loss.backward()
    opt.step()
print(f"digits, 1000 steps: test accuracy {(model(Tensor(test_x)).data.argmax(1) == test_y).mean():.3f}")

for batch, width, steps in ((64, 64, 1000), (256, 256, 300), (1024, 1024, 60)):
    data = np.random.default_rng(0).normal(size=(batch, width))
    labels = np.random.default_rng(1).integers(0, 10, batch)
    manual_seed(0)
    model = Sequential(Linear(width, width), ReLU(), Linear(width, 10))
    opt = SGD(model.parameters(), lr=0.01)
    start = time.perf_counter()
    for _ in range(steps):
        loss = cross_entropy(model(Tensor(data)), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    ours = (time.perf_counter() - start) / steps
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.ReLU(), torch.nn.Linear(width, 10)).double()
    sgd = torch.optim.SGD(net.parameters(), lr=0.01)
    td, tl = torch.tensor(data), torch.tensor(labels)
    start = time.perf_counter()
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(net(td), tl)
        sgd.zero_grad()
        loss.backward()
        sgd.step()
    theirs = (time.perf_counter() - start) / steps
    print(f"batch and width {batch:4d}: ours {ours * 1e3:7.2f} ms, PyTorch {theirs * 1e3:7.2f} ms, "
          f"ratio {ours / theirs:.1f}")
