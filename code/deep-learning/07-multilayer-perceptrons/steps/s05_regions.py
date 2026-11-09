import torch
from lab.nets import mlp


def patterns(model, grid):
    """The on/off state of every ReLU at each grid point, as one integer per point."""
    states, x = [], grid
    for layer in model:
        x = layer(x)
        if isinstance(layer, torch.nn.ReLU):
            states.append(x > 0)
    bits = torch.cat(states, dim=1).long()
    return torch.unique(bits, dim=0).shape[0], sum(s.shape[1] for s in states)


axis = torch.linspace(-3, 3, 800)
grid = torch.cartesian_prod(axis, axis)
for sizes in ((2, 16, 2), (2, 8, 8, 2), (2, 4, 4, 4, 4, 2), (2, 32, 2), (2, 16, 16, 2)):
    counts = []
    for seed in range(5):
        torch.manual_seed(seed)
        with torch.no_grad():
            found, units = patterns(mlp(sizes), grid)
        counts.append(found)
    params = sum(p.numel() for p in mlp(sizes).parameters())
    print(f"{sizes!s:22s} {units:3d} units {params:5d} parameters  regions on the grid {counts}")
