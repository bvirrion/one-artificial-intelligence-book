"""max(0, x): what software returns at the kink, and how often anyone lands on it."""
import numpy as np
import torch

x = torch.tensor([-1.0, 0.0, 1.0], requires_grad=True)
torch.relu(x).sum().backward()
print("torch: slope of max(0, x) at -1, 0, 1:", x.grad.tolist())

y = torch.tensor([0.0], requires_grad=True)
torch.abs(y).sum().backward()
print("torch: slope of |x| at 0:", y.grad.tolist())

rng = np.random.default_rng(0)
samples = rng.normal(size=10_000_000)
print("exact zeros in ten million normal draws:", int((samples == 0.0).sum()))
print("within 1e-5 of the kink:", int((np.abs(samples) < 1e-5).sum()))
print("rounded to whole numbers first, exact zeros:", int((np.round(samples) == 0.0).sum()))
