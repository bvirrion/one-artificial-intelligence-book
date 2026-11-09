import numpy as np
from lab.micro import Linear, ReLU, Sequential, Tensor, manual_seed

manual_seed(0)
model = Sequential(Linear(64, 32), ReLU(), Linear(32, 10))
for name, p in model.named_parameters():
    print(f"{name:10s} {p.shape!s}")
x = Tensor(np.ones((8, 64)))
for i in (0, 1, 2):
    x = model[i](x)
    print(f"after {type(model[i]).__name__:7s}: {x.shape}")
print("parameters:", model.num_parameters())
