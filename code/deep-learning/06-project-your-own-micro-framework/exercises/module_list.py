"""A list of modules that registers them."""
import numpy as np
from lab.micro import SGD, Linear, Module, Tensor, cross_entropy, manual_seed


class ModuleList(Module):
    def __init__(self, modules):
        super().__init__()
        for i, m in enumerate(modules):
            setattr(self, str(i), m)

    def __iter__(self):
        return iter(self._children.values())


class Net(Module):
    def __init__(self, width):
        super().__init__()
        self.hidden = ModuleList([Linear(2, width), Linear(width, width)])
        self.head = Linear(width, 2)

    def forward(self, x):
        for layer in self.hidden:
            x = layer(x).relu()
        return self.head(x)


rng = np.random.default_rng(0)
x = rng.normal(size=(400, 2))
y = (x[:, 0] * x[:, 1] > 0).astype(int)
manual_seed(0)
model = Net(32)
opt = SGD(model.parameters(), lr=0.3)
for _ in range(600):
    loss = cross_entropy(model(Tensor(x)), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
print(model.num_parameters(), "parameters", f"loss {loss.data:.3f}")
print(list(model.state_dict())[:4])
