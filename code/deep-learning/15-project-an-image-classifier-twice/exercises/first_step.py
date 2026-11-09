"""The first step's gradients, same weights and same batch, in float32 and in float64 against micro."""
import numpy as np
import torch
from lab import micro
from twin_steps import load

run = load("s08_float64")
batch = run["plan"](0)[0]
model = micro.Sequential(micro.Linear(784, 256), micro.ReLU(), micro.Linear(256, 10))
model.load_state_dict(run["start"](0))
micro.cross_entropy(model(micro.Tensor(run["x64"][batch])), run["y"][batch]).backward()
ours = dict(model.named_parameters())
for dtype in (torch.float32, torch.float64):
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(784, 256), torch.nn.ReLU(), torch.nn.Linear(256, 10)).to(dtype)
    x = torch.from_numpy(run["x64"][batch]).to(dtype)
    torch.nn.functional.cross_entropy(net(x), torch.from_numpy(run["y"][batch])).backward()
    gaps = [np.abs(p.grad.double().numpy() - ours[n].grad).max() / np.abs(ours[n].grad).max()
            for n, p in net.named_parameters()]
    print(f"{str(dtype):14s} largest relative gradient gap by tensor: " + " ".join(f"{g:.1e}" for g in gaps))
