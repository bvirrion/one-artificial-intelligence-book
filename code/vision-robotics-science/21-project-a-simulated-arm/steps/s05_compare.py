"""The comparison: the controller and the policy on the same 100 starts, each with its
interval, and their difference with a paired interval."""
import acceptance
import numpy as np

POLICY = {"shift": 0.0, "dagger": 0}
c, p = acceptance.result("controller"), acceptance.result(POLICY)
for name, r in (("controller", c), ("policy", p)):
    lo, hi = acceptance.wilson(r.success.sum(), len(r.success))
    print(f"{name:10s} {r.success.sum():3d} of 100, interval {lo:.0%} to {hi:.0%}; "
          f"time to the mark: median {np.median(r.time[r.success]):.1f} s")
lo, hi = acceptance.paired(c.success, p.success)
print(f"controller minus policy: {c.success.mean() - p.success.mean():+.0%}, paired interval "
      f"{lo:+.0%} to {hi:+.0%}")
print(f"both succeed {np.sum(c.success & p.success)}, the controller only "
      f"{np.sum(c.success & ~p.success)}, the policy only {np.sum(~c.success & p.success)}, "
      f"neither {np.sum(~c.success & ~p.success)}")
