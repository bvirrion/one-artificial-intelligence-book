"""Exercise 6: where the most used code of the plain model appears, and what it decodes to."""
import _path  # noqa: F401
import torch
from s05_train import fashion, trained
from s06_collapse import counts

model, _ = trained()
x = fashion()[1]
top = counts(model, x).argmax()
with torch.no_grad():
    idx = model(x)[1]
    alone = model.decode(torch.full((1, 7, 7), int(top)))
share = (idx == top).float().mean(0)
print(f"code {int(top)}: share of each of the 7x7 positions (rows top to bottom)")
for row in share:
    print(" ".join(f"{v:4.2f}" for v in row.tolist()))
print(f"a grid of only this code decodes to a mean grey value of {alone.mean():.3f}"
      f" (white background 0, ink up to 1); max {alone.max():.3f}")
