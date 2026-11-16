"""Exercise 8: Grad-CAM at the first convolution's ReLU (28 x 28) and at the second (14 x 14), on
marked test shirts of the marked model: share of the map on the two marked pixels."""
import _load  # noqa: F401
import torch
from explain import SHIRT, data, gradcam, mark, trained

model = trained("marked")
_, _, vx, vy = data()
x = mark(vx[vy == SHIRT][:100])
c = torch.full((len(x),), SHIRT)
for layer, size in [(1, 28), (4, 14)]:
    m = gradcam(model, x, c, layer=layer)
    full = m.sum((1, 2, 3)) > 0
    share = m[full][..., 0, :2].sum((1, 2)) / m[full].sum((1, 2, 3))
    text = f"{share.mean():.3f}" if full.any() else "none"
    print(f"Grad-CAM at a {size} x {size} layer: {int(full.sum())} of 100 maps not empty;"
          f" share on the mark {text}")
