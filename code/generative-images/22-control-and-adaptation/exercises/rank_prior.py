"""Adapter rank 1, 4 and 16, each without and with prior preservation (weight 1)."""
import _path  # noqa: F401
from s08_drift import fine_tune, report
from s09_prior import prior_set

own = prior_set()
for r in (1, 4, 16):
    for prior in (0.0, 1.0):
        report(f"rank {r:2}, prior {prior}", fine_tune(r=r, prior=prior, prior_set=own))
