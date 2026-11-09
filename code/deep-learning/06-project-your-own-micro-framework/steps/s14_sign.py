import types
from pathlib import Path

import lab.micro
import numpy as np
from sklearn.datasets import load_digits

SOURCE = Path(lab.micro.__file__).read_text(encoding="utf8")
assert "lambda g: (g * mask,)" in SOURCE
m = types.ModuleType("mutant")
exec(SOURCE.replace("lambda g: (g * mask,)", "lambda g: (-g * mask,)"), m.__dict__)

digits = load_digits()
x, y = digits.data / 16.0, digits.target
m.manual_seed(0)
model = m.Sequential(m.Linear(64, 32), m.ReLU(), m.Linear(32, 10))
opt = m.SGD(model.parameters(), lr=0.5)
for step in range(301):
    loss = m.cross_entropy(model(m.Tensor(x)), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 100 == 0:
        accuracy = (model(m.Tensor(x)).data.argmax(1) == y).mean()
        print(f"step {step:3d}  loss {loss.data:.3f}  accuracy {accuracy:.3f}")

model = m.Sequential(m.Linear(4, 3), m.ReLU(), m.Linear(3, 2))
probe, labels = np.random.default_rng(0).normal(size=(5, 4)), np.array([0, 1, 1, 0, 1])
weight = model[0].weight
model.zero_grad()
m.cross_entropy(model(m.Tensor(probe)), labels).backward()
h = 1e-6
weight.data[0, 0] += h
up = m.cross_entropy(model(m.Tensor(probe)), labels).data
weight.data[0, 0] -= 2 * h
down = m.cross_entropy(model(m.Tensor(probe)), labels).data
print(f"one entry: engine {weight.grad[0, 0]:.6f}, finite difference {(up - down) / (2 * h):.6f}")
