import torch
from torch import nn

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
kept = {}


def keep(name):
    def hook(module, inputs, output):
        kept[name] = output.detach()

    return hook


handles = [m.register_forward_hook(keep(f"{i}:{type(m).__name__}")) for i, m in enumerate(net)]
out = net(torch.randn(16, 4))
for name, value in kept.items():
    print(f"{name:10s} shape {tuple(value.shape)}  mean {value.mean():+.3f}")
for handle in handles:
    handle.remove()
kept.clear()
net(torch.randn(16, 4))
print("after remove, kept", len(kept))
