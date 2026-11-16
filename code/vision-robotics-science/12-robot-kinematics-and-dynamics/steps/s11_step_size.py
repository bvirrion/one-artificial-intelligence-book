"""The step size: the gentle swing of s10 again, from 50 ms steps down to 1 ms. The energy
change after 10 s, and the worst change on the way, for each method; then the largest step
whose worst change stays within 10 % of the swing's own energy, its height above the arm
hanging straight down."""
import numpy as np
from lab.arm import PlanarArm

arm = PlanarArm(lengths=(1.0, 0.8), masses=(1.0, 0.8))
swing = arm.energy([-1.2, 0.2], [0, 0]) - arm.energy([-np.pi / 2, 0], [0, 0])
print(f"the swing's energy: {swing:.3f} J; 10 % of it: {swing / 10:.3f} J")
print(f"{'step':>8}{'explicit: end':>15}{'worst':>9}{'semi-implicit: end':>21}{'worst':>9}")
usable = {}
for dt in (5e-2, 2e-2, 1e-2, 4e-3, 1e-3):
    row = []
    for integrator in ("explicit", "semi-implicit"):
        q, qd = np.array([-1.2, 0.2]), np.zeros(2)
        e0, worst = arm.energy(q, qd), 0.0
        for _ in range(int(round(10.0 / dt))):
            q, qd = arm.step(q, qd, np.zeros(2), dt, integrator)
            change = arm.energy(q, qd) - e0
            worst = max(worst, abs(change))
        row += [change, worst]
        if worst < swing / 10:
            usable.setdefault(integrator, dt)
    print(f"{dt * 1000:>5.0f} ms{row[0]:>+15.3f}{row[1]:>9.3f}{row[2]:>+21.3f}{row[3]:>9.3f}")
for integrator in ("explicit", "semi-implicit"):
    print(f"largest usable step, {integrator}: {usable[integrator] * 1000:.0f} ms")
