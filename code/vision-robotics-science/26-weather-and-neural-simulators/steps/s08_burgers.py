"""A fluid with fronts: Burgers' equation from one smooth start, solved on 1,024 points.
The steepest slope as the wave steepens, and two checks of the solver."""
import burgers
import numpy as np

u0 = burgers.initial(0)
dx = 2 * np.pi / len(u0)
u = u0
for t in (0.0, 0.25, 0.5, 0.75, 1.0):
    if t:
        u = burgers.solve(u, t=0.25)
    print(f"t = {t:.2f}: largest |u| {np.abs(u).max():.2f}, steepest slope "
          f"{np.abs(np.diff(u, append=u[:1])).max() / dx:6.1f}")
half_step = burgers.solve(u0, dt=5e-4)
fine = burgers.solve(burgers.initial(0, 2048))[::2]
print(f"checks at t = 1: half the time step changes u by {np.abs(u - half_step).max():.0e}, "
      f"twice the points by {np.abs(u - fine).max():.0e}")
