"""A damper in the contact: the floor's force is k depth - c speed. The coefficient of
restitution, rebound speed over impact speed, is the square root of the bounce height."""
import numpy as np
from s01_drop import drop, first_bounce

K = 1e4
for c in (0.0, 10.0, 40.0, 100.0):
    zeta = c / (2 * np.sqrt(K))
    linear = np.exp(-zeta * np.pi / np.sqrt(1 - zeta**2))
    e = np.sqrt(first_bounce(drop(K, c)))
    print(f"c = {c:5.1f} N s/m (damping ratio {zeta:.2f}): restitution {e:.3f}; "
          f"a damped spring's half-cycle {linear:.3f}")
