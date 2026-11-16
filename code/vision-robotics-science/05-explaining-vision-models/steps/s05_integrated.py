"""Integrated gradients from a black image, with 5, 20 and 50 steps along the path; the
sum of each map against the change of the logit from the baseline to the image."""
import torch
from explain import data, integrated, trained

model = trained()
_, _, vx, _ = data()
x = vx[:100]
c = model(x).argmax(1)
with torch.no_grad():
    change = (model(x) - model(torch.zeros_like(x))).gather(1, c[:, None])[:, 0]
print(f"logit change, black image to test image: mean {change.mean():.2f},"
      f" smallest {change.abs().min():.2f}")
for steps in (5, 20, 50):
    total = integrated(model, x, c, steps=steps).sum((1, 2, 3))
    error = ((total - change).abs() / change.abs()).max()
    print(f"{steps:2d} steps: sum of the map against the logit change,"
          f" largest error {error:.2%}")
