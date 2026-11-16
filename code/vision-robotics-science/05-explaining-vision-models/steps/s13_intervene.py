"""The test that settles it: intervene. For each marked test shirt, remove the mark
and see whether the decision changes; then remove instead the pixels each map ranks
highest, as many as the mark."""
import torch
from explain import METHODS, SHIRT, data, mark, trained

model = trained("marked")
_, _, vx, vy = data()
x = mark(vx[vy == SHIRT][:100])
c = torch.full((len(x),), SHIRT)
with torch.no_grad():
    before = model(x).softmax(1)[:, SHIRT]
    after = model(vx[vy == SHIRT][:100]).softmax(1)[:, SHIRT]
print(f"mark removed: shirt probability {before.mean():.3f} -> {after.mean():.3f};"
      f" decisions changed {((before > 0.5) != (after > 0.5)).float().mean():.2f}")
for name, method in METHODS.items():
    m = method(model, x, c).abs().view(len(x), -1)
    ranked = m.max(1).values > 0                       # an empty map ranks nothing
    top = m.argsort(1, descending=True)[:, :2]
    z = x.clone().view(len(x), -1).scatter(1, top, 0.0).view_as(x)
    with torch.no_grad():
        p = model(z).softmax(1)[:, SHIRT][ranked]
    text = f"{p.mean():.3f} ({len(p)} maps)" if len(p) else "none, every map is empty"
    print(f"{name:>13}: its top 2 pixels removed: shirt probability {text}")
