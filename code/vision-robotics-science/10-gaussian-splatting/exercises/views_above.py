"""Exercise 8: five more training views from above, between s12's five; held-out views on the
ring and s12's views from above, against the cached fit on the ring alone."""
import _load  # noqa: F401
from _fit import ABOVE_TRAIN, fit, report
from splats import fitted

report("20 ring views", fitted(init="surface"))
report("20 ring views + 5 from above", fit(extra=ABOVE_TRAIN))
