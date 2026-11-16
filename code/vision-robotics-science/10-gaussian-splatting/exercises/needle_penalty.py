"""Exercise 7: a penalty on the log of each splat's longest-to-shortest axis ratio beyond 10,
at two weights, against the cached fit without one; held-out views on the ring and from
above."""
import _load  # noqa: F401
from _fit import fit, report
from splats import fitted

report("no penalty", fitted(init="surface"))
for weight in (1e-3, 1e-2):
    report(f"penalty {weight:g}", fit(penalty=weight))
