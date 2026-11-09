import torch
from torch import nn


def rss_mib():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096 / 2**20


torch.manual_seed(0)
base = rss_mib()
model = nn.Sequential(nn.Linear(1024, 2048), nn.ReLU(), nn.Linear(2048, 2048), nn.ReLU(), nn.Linear(2048, 10))
params = sum(p.numel() for p in model.parameters())
print(f"{params:,} parameters, {params * 4 / 2**20:.1f} MiB computed, RSS rose by {rss_mib() - base:.1f} MiB")
weights = {p.untyped_storage().data_ptr() for p in model.parameters()}
x = torch.zeros(1024, 1024)


def forward_and_count():
    kept = {}

    def pack(t):
        if t.untyped_storage().data_ptr() not in weights:
            kept[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        return model(x), sum(kept.values()) / 2**20


with torch.no_grad():
    out, kept = forward_and_count()
print(f"no_grad: output requires_grad {out.requires_grad}, activations kept {kept:.1f} MiB")
out, kept = forward_and_count()
print(f"grad:    output requires_grad {out.requires_grad}, activations kept {kept:.1f} MiB")
before = rss_mib()
out.sum().backward()
grad_mib = sum(p.grad.nbytes for p in model.parameters()) / 2**20
print(f"backward: gradients {grad_mib:.1f} MiB, RSS rose by {rss_mib() - before:.1f} MiB")
