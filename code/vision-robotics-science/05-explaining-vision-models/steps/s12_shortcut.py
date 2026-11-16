"""A planted shortcut: every training shirt carries a mark, its two top-left pixels
set to white (trained once, then cached). The model's accuracy on test shirts with
and without the mark, and the share of each map's |attribution| on the two marked
pixels."""
import torch
from explain import METHODS, SHIRT, data, mark, summary, trained

model = trained("marked")
_, _, vx, vy = data()
shirts = vx[vy == SHIRT]
others = vx[vy != SHIRT]
with torch.no_grad():
    for name, x in (("shirts with the mark", mark(shirts)),
                    ("shirts without it", shirts)):
        right = (model(x).argmax(1) == SHIRT).float().mean()
        print(f"{name:>24}: accuracy {right:.3f}")
    called = (model(mark(others)).argmax(1) == SHIRT).float().mean()
print(f"{'other items, marked':>24}: called a shirt {called:.3f}")
x = mark(shirts[:100])
c = torch.full((len(x),), SHIRT)
for name, method in METHODS.items():
    m = method(model, x, c).abs()
    share = (m[..., 0, :2].sum((1, 2)) / m.sum((1, 2, 3))).numpy()  # nan: empty map
    text = summary(share) if (share == share).any() else "none, every map is empty"
    print(f"{name:>13}: share on the mark {text} (2 of 784 pixels: 0.003)")
