"""A block of 1 kg slid across a table at 0.5, 1 and 2 m/s, with Coulomb friction mu = 0.3
smoothed into -mu N tanh(v / eps), a law with no discontinuity for the integrator to meet."""
import numpy as np
from s01_drop import G

MU = 0.3


def slide(v0, eps=0.01, dt=1e-3, seconds=3.0, slope=0.0):
    """Positions of a block of 1 kg on a slope (radians, down the slope negative)."""
    x, v, xs = 0.0, v0, []
    normal = G * np.cos(slope)
    for _ in range(int(round(seconds / dt))):
        v += dt * (-G * np.sin(slope) - MU * normal * np.tanh(v / eps))
        x += dt * v
        xs.append(x)
    return np.array(xs)


if __name__ == "__main__":
    for v0 in (0.5, 1.0, 2.0):
        xs = slide(v0)
        print(f"pushed at {v0} m/s: slides {xs[-1] * 100:5.1f} cm; Coulomb's law gives "
              f"{v0**2 / (2 * MU * G) * 100:5.1f} cm")
