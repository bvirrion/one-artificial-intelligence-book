import torch
import torch.nn.functional as F

x = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0], requires_grad=True)
print("x       " + "".join(f"{v:8.2f}" for v in x.tolist()))
for name, f in (("ReLU", F.relu), ("GELU", F.gelu), ("SiLU", F.silu)):
    y = f(x)
    (slope,) = torch.autograd.grad(y.sum(), x)
    print(f"{name:7s} " + "".join(f"{v:8.3f}" for v in y.tolist()))
    print("  slope " + "".join(f"{v:8.3f}" for v in slope.tolist()))
