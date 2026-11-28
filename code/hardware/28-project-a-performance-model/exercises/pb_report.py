"""Weekend problem 28: the model's report, and a stricter test: leave one row of Narayanan's
table out, fit f and o on the other nine, predict the row left out; ten times. Published
inputs; a model."""
from statistics import median

import common  # noqa: F401
from acceptance import fit
from points import POINTS
from throughput import error

table = [x for x in POINTS if x.paper == "F1"]
loo = {}
for x in table:
    f, o = fit([y for y in table if y is not x])
    loo[x.name] = (f, error(x, f, o))
for name, (f, e) in loo.items():
    print(f"  {name:5} fitted on the nine others: f = {f:.2f}, error {e:+6.1%}")
errors = [abs(e) for _, e in loo.values()]
print(f"leave-one-out: median {median(errors):.1%}, worst {max(errors):.1%}")
