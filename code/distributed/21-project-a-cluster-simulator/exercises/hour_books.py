"""Exercise 3: where every hour of a run goes. The wall time is the work plus the saves that completed, the work
and saving lost to failures, the restarts and the waits; machine-hours are n times each."""
from lab.clustersim import Job, Machines, fixed, simulate

n = 1000
for name, machines in (("instant replacement", Machines(n, 1700.0)),
                       ("8 spares, 24 h repair", Machines(n, 1700.0, spares=8, repair=24.0))):
    r = simulate(machines, Job(200.0, 1 / 6, 1 / 3), fixed(0.646), seed=3)
    parts = {"work": r.work, "saving": r.saving, "redone": r.redone, "restarting": r.restarting, "waiting": r.waiting}
    total = sum(parts.values())
    print(f"{name}: wall {r.wall:.4f} h; " + ", ".join(f"{k} {v:.4f}" for k, v in parts.items()))
    print(f"  sum {total:.4f} h, wall - sum = {r.wall - total:.1e} h; lost compute {n * (r.wall - r.work):,.0f}"
          f" machine-hours, overhead {r.overhead:.3f}")
