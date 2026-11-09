"""How many pieces, in one dimension: the bound, random weights, and the sawtooth, against parameters."""
import torch
from lab.nets import mlp


def pieces(model, lo=-5.0, hi=5.0, n=2**18):
    """Distinct activation patterns met along a line: each is one linear piece, if no pattern returns."""
    x = torch.linspace(lo, hi, n).unsqueeze(1)
    states, h = [], x
    with torch.no_grad():
        for layer in model:
            h = layer(h)
            if isinstance(layer, torch.nn.ReLU):
                states.append(h > 0)
    bits = torch.cat(states, dim=1)
    return 1 + int((bits[1:] != bits[:-1]).any(dim=1).sum().item())


print("sizes                  units  params  pieces from random weights")
for sizes in ((1, 8, 1), (1, 16, 1), (1, 32, 1), (1, 8, 8, 1), (1, 16, 16, 1), (1, 4, 4, 4, 4, 1), (1, 8, 8, 8, 8, 1)):
    counts = []
    for seed in range(20):
        torch.manual_seed(seed)
        counts.append(pieces(mlp(sizes)))
    params = sum(p.numel() for p in mlp(sizes).parameters())
    units = sum(sizes[1:-1])
    print(f"{sizes!s:22s} {units:5d} {params:7d}  mean {sum(counts) / len(counts):6.1f}  most {max(counts):3d}")
print()
print("depth k  sawtooth pieces  sawtooth params  one hidden layer: units, params for the same pieces")
for k in (1, 2, 4, 8, 16, 20):
    pieces_needed = 2**k
    units = pieces_needed - 1
    print(f"{k:7d}  {pieces_needed:15d}  {10 * k:15d}  {units:8d} {3 * units + 1:10d}")
