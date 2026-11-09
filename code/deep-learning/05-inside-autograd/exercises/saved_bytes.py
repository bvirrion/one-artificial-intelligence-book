"""What a graph keeps, one tensor at a time, for a small network and a batch of 64."""
import torch
from torch import nn

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10))
x, y = torch.randn(64, 64), torch.randint(0, 10, (64,))
seen = []
params = {id(p) for p in net.parameters()}


def pack(t):
    seen.append((tuple(t.shape), t.nbytes, id(t) in params))
    return t


with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
    loss = nn.functional.cross_entropy(net(x), y)
for shape, nbytes, _ in seen:
    print(f"saved {shape!s:12} {nbytes:7d} bytes")
print("total", sum(s[1] for s in seen), "bytes")
