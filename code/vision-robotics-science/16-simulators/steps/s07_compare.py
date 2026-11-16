"""The same push, 1 m/s across the table, in both contact models and at four time steps.
Coulomb's law says 17.0 cm."""
from s04_friction import slide
from s06_impulse import slide_impulse

for dt in (1e-4, 1e-3, 1e-2, 3e-2):
    smooth, exact = slide(1.0, dt=dt)[-1], slide_impulse(1.0, dt=dt)[-1]
    print(f"step {dt * 1000:5.1f} ms: smoothed friction {smooth * 100:6.1f} cm, "
          f"impulses {exact * 100:5.1f} cm")
