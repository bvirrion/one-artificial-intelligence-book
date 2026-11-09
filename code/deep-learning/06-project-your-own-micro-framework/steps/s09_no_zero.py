import numpy as np
from lab.micro import SGD, Linear, ReLU, Sequential, Tensor, cross_entropy, manual_seed
from sklearn.datasets import load_digits

digits = load_digits()
x, y = digits.data / 16.0, digits.target
for lr in (0.1, 0.5):
    for reset in (True, False):
        manual_seed(0)
        model = Sequential(Linear(64, 32), ReLU(), Linear(32, 10))
        opt = SGD(model.parameters(), lr=lr)
        losses = []
        for step in range(1001):
            loss = cross_entropy(model(Tensor(x)), y)
            if reset:
                opt.zero_grad()
            loss.backward()
            opt.step()
            if step in (100, 300, 1000):
                losses.append(f"{loss.data:7.3f}")
        size = np.sqrt(sum((p.grad**2).sum() for p in model.parameters()))
        print(f"lr {lr}  zero_grad {reset!s:5}  loss at 100, 300, 1000: {' '.join(losses)}  |grad| {size:6.2f}")
