"""The baseline is a choice: integrated gradients from black, from a blurred copy of
the image, and from uniform noise. Share of the attribution on background pixels
(value 0) and agreement between the maps."""
import torch
from explain import data, integrated, rank, trained
from scipy.ndimage import gaussian_filter

model = trained()
_, _, vx, _ = data()
x = vx[:100]
c = model(x).argmax(1)
torch.manual_seed(0)
blurred = torch.tensor(gaussian_filter(x.numpy(), (0, 0, 5, 5)))
baselines = {"black": torch.zeros_like(x), "blurred": blurred,
             "noise": torch.rand_like(x)}
maps = {name: integrated(model, x, c, b) for name, b in baselines.items()}
background = x == 0
print(f"background: {background.float().mean():.0%} of the pixels")
for name, m in maps.items():
    share = (m.abs() * background).sum((1, 2, 3)) / m.abs().sum((1, 2, 3))
    print(f"{name:>7}: share on the background {share.mean():.3f},"
          f" rank correlation with black {rank(m, maps['black']).mean():.3f}")
