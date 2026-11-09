import numpy as np
from lab.micro import SGD, Linear, Module, ReLU, Sequential, Tensor, cross_entropy, manual_seed


class WithList(Module):
    def __init__(self, width):
        super().__init__()
        self.hidden = [Linear(2, width), Linear(width, width)]
        self.head = Linear(width, 2)

    def forward(self, x):
        for layer in self.hidden:
            x = layer(x).relu()
        return self.head(x)


class WithSequential(Module):
    def __init__(self, width):
        super().__init__()
        self.hidden = Sequential(Linear(2, width), ReLU(), Linear(width, width), ReLU())
        self.head = Linear(width, 2)

    def forward(self, x):
        return self.head(self.hidden(x))


rng = np.random.default_rng(0)
x = rng.normal(size=(400, 2))
y = (x[:, 0] * x[:, 1] > 0).astype(int)
for build in (WithList, WithSequential):
    manual_seed(0)
    model = build(32)
    opt = SGD(model.parameters(), lr=0.3)
    for _ in range(600):
        loss = cross_entropy(model(Tensor(x)), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    accuracy = (model(Tensor(x)).data.argmax(1) == y).mean()
    print(f"{build.__name__:15s} {model.num_parameters():5d} parameters  loss {loss.data:.3f}  accuracy {accuracy:.3f}")
