import torch
from torch import nn

print("torch", torch.__version__, " cuda available:", torch.cuda.is_available())
model = nn.Sequential(nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 10))
print("on cpu ", next(model.parameters()).device)

with torch.device("meta"):
    meta = nn.Sequential(nn.Linear(100_000, 100_000), nn.ReLU(), nn.Linear(100_000, 10))
params = sum(p.numel() for p in meta.parameters())
print(f"meta model: {params:,} parameters, {params * 4 / 2**30:.1f} GiB if real")
out = meta(torch.zeros(8, 100_000, device="meta"))
print("meta output", out.shape, out.device)
print("reading a value:")
try:
    out[0, 0].item()
except Exception as err:
    print("  ", type(err).__name__, str(err)[:70])
torch.zeros(1, device="cuda")
