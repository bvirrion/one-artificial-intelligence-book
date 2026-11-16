"""Contact by constraints, at the level of velocities. Each step, find the impulses that make
the new velocity admissible: a normal impulse that is never pulling and is zero once the
block separates (complementarity), and a friction impulse inside the cone |f| <= mu n that
stops the sliding if it can. For one contact the projections below solve it exactly."""
import numpy as np
from s01_drop import G
from s04_friction import MU


def contact_step(vn, vt, dt, slope, mass=1.0, mu=MU):
    """The new normal and tangential velocities of a block on a slope (radians)."""
    vn_free, vt_free = vn - dt * G * np.cos(slope), vt - dt * G * np.sin(slope)
    normal = max(0.0, -mass * vn_free)                    # push only if it would sink
    friction = np.clip(-mass * vt_free, -mu * normal, mu * normal)   # inside the cone
    return vn_free + normal / mass, vt_free + friction / mass


def slide_impulse(v0, dt=1e-3, seconds=3.0, slope=0.0):
    x, vn, vt, xs = 0.0, 0.0, v0, []
    for _ in range(int(round(seconds / dt))):
        vn, vt = contact_step(vn, vt, dt, slope)
        x += dt * vt
        xs.append(x)
    return np.array(xs)


if __name__ == "__main__":
    for degrees in (10, 20):
        seconds = 60 if degrees == 10 else 1
        xs = slide_impulse(0.0, seconds=seconds, slope=np.radians(degrees))
        print(f"{degrees} deg slope: after {seconds} s the block is "
              f"{max(0.0, -xs[-1]) * 100:.2f} cm down")
    a = G * (np.sin(np.radians(20)) - MU * np.cos(np.radians(20)))
    print(f"Coulomb's law on 20 deg: {a / 2 * 100:.2f} cm in 1 s; "
          f"pushed at 1 m/s on the table, {slide_impulse(1.0)[-1] * 100:.1f} cm")
