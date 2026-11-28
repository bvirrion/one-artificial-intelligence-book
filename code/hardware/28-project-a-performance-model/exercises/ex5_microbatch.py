"""Exercise 28.5: the assumed microbatch of one sequence, doubled: half as many microbatches,
so the bubble doubles (v = 1/2 in the model). The fit and Narayanan's held-out rows, beside
the same with one sequence. Published inputs, one assumption moved; a model."""
import common  # noqa: F401
from acceptance import fit
from points import dev, test
from throughput import error

rows = [x for x in test if x.paper == "F1"]
for b in (1, 2):
    f, o = fit(dev, v=1 / b)
    errs = ", ".join(f"{x.name} {error(x, f, o, v=1 / b):+.1%}" for x in rows)
    print(f"microbatch of {b}: f = {f:.2f}; {errs}")
