"""Simulation: the arm let go with no torque and no friction, stepped at 1 ms for 10 s by
explicit Euler (q moves with the old velocity) and semi-implicit Euler (velocity first).
Energy should stay where it started. First a gentle swing, then a violent tumble."""
import numpy as np
from lab.arm import PlanarArm

arm = PlanarArm(lengths=(1.0, 0.8), masses=(1.0, 0.8))


def energy_change(q0, integrator, seconds=10.0, dt=1e-3, every=2.5):
    q, qd = np.array(q0, float), np.zeros(2)
    e0, changes = arm.energy(q, qd), []
    for k in range(1, int(round(seconds / dt)) + 1):
        q, qd = arm.step(q, qd, np.zeros(2), dt, integrator)
        if k % int(round(every / dt)) == 0:
            changes.append(arm.energy(q, qd) - e0)
    return changes


for name, q0 in (("gentle swing", [-1.2, 0.2]), ("violent tumble", [1.0, 0.5])):
    print(f"{name} from q = {q0} rad, energy change in J at 2.5, 5, 7.5 and 10 s:")
    for integrator in ("explicit", "semi-implicit"):
        changes = " ".join(f"{c:+8.3f}" for c in energy_change(q0, integrator))
        print(f"  {integrator:>13}: {changes}")
