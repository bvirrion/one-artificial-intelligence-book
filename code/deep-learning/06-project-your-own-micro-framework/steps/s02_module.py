import numpy as np
from lab.micro import Module, Parameter, Tensor


class Scale(Module):
    def __init__(self):
        super().__init__()
        self.factor = Parameter(np.array(2.0))

    def forward(self, x):
        return x * self.factor


class TwoScales(Module):
    def __init__(self):
        super().__init__()
        self.first = Scale()
        self.second = Scale()
        self.offset = Parameter(np.array([1.0, 2.0, 3.0]))
        self.note = Tensor(np.zeros(100))

    def forward(self, x):
        return self.second(self.first(x)) + self.offset


model = TwoScales()
for name, p in model.named_parameters():
    print(f"{name:15s} shape {p.shape!s}")
print("count:", model.num_parameters())
print("output:", model(Tensor(np.array([1.0, 1.0, 1.0]))).data)
