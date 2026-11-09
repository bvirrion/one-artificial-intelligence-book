"""A weight stored as a plain Tensor: it gets a gradient, and it does not move."""
import numpy as np
from lab.micro import SGD, Linear, Module, Tensor, cross_entropy, manual_seed


class Net(Module):
    def __init__(self):
        super().__init__()
        self.a = Linear(2, 8)
        self.scale = Tensor(np.ones((8,)))
        self.b = Linear(8, 2)

    def forward(self, x):
        return self.b(self.a(x).relu() * self.scale)


manual_seed(0)
model = Net()
x = np.random.default_rng(0).normal(size=(100, 2))
y = (x.sum(1) > 0).astype(int)
opt = SGD(model.parameters(), lr=0.1)
for _ in range(100):
    opt.zero_grad()
    cross_entropy(model(Tensor(x)), y).backward()
    opt.step()
print("listed:", [n for n, _ in model.named_parameters()])
print("gradient size on scale:", float(np.abs(model.scale.grad).max()) > 0)
print("scale moved:", not np.array_equal(model.scale.data, np.ones(8)))
print("in the state dict:", "scale" in model.state_dict())
