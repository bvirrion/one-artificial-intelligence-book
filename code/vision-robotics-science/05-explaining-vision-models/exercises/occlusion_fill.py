"""Exercise 5: occlusion with patches filled with black (0), mid-grey (0.5) and the mean test
pixel. Share of each map on background pixels, and rank correlation between the maps."""
import _load  # noqa: F401
import torch
from explain import data, rank, trained

model = trained()
_, _, vx, _ = data()
x = vx[:100]
c = model(x).argmax(1)


def occlusion(fill, patch=4, stride=2):
    with torch.no_grad():
        base = model(x).gather(1, c[:, None])[:, 0]
        drop, count = torch.zeros_like(x), torch.zeros_like(x)
        for i in range(0, 25, stride):
            for j in range(0, 25, stride):
                z = x.clone()
                z[..., i:i + patch, j:j + patch] = fill
                d = base - model(z).gather(1, c[:, None])[:, 0]
                drop[..., i:i + patch, j:j + patch] += d[:, None, None, None]
                count[..., i:i + patch, j:j + patch] += 1
    return drop / count


fills = {"black": 0.0, "grey": 0.5, f"mean {vx.mean():.3f}": float(vx.mean())}
maps = {name: occlusion(v) for name, v in fills.items()}
background = x == 0
for name, m in maps.items():
    share = (m.abs() * background).sum((1, 2, 3)) / m.abs().sum((1, 2, 3))
    print(f"{name:>10}: share on the background {share.mean():.3f};"
          f" rank correlation with black {rank(m, maps['black']).mean():.3f}")
