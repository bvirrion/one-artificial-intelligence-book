"""Exercise 4: the layout and detail error of the small U-Nets with and without skips."""
import _path  # noqa: F401
from lab.images import load_fashion
from s01_needs import errors
from s03_no_skip import tiny
from s05_planted import rescaled

x0, s = load_fashion()[2][:500] * 2 - 1, rescaled(100)
print("model          step  layout error  detail error")
for name in ("tiny-skips", "tiny-no-skips"):
    model = tiny(name)[0]
    for k in (90, 50, 10):
        layout, detail = errors(model, s, x0, k)
        print(f"{name:13}  {k:4}  {layout:12.4f}  {detail:12.4f}")
