"""Exercise 28.3: the other half of Narayanan's table as the development set: the fitted f,
the worst error on the half it was not fitted on, and the verdict. Published inputs; a model."""
import common  # noqa: F401
from acceptance import accept, fit
from points import POINTS, dev
from throughput import error

table = [x for x in POINTS if x.paper == "F1"]
other_half = [x for x in table if x not in dev]
others = [x for x in POINTS if x.paper != "F1"]
for name, fitted, held in (("chapter split", dev, other_half), ("swapped", other_half, dev)):
    f, o = fit(fitted)
    worst = max(abs(error(x, f, o)) for x in held)
    print(f"{name}: f = {f:.2f}, o = {o:.1f}; held-out rows worst {worst:.1%}")
    print(f"  {accept(fitted, held + others, f, o)}")
