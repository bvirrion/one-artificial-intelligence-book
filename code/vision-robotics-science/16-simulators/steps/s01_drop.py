"""A ball of 1 kg dropped from 1 m on a floor that pushes back like a spring of stiffness k
while the ball is below it: penalty contact. Semi-implicit Euler, 1 ms steps, 2 s."""
import numpy as np

G = 9.81


def drop(k, c=0.0, dt=1e-3, seconds=2.0, height=1.0, mass=1.0):
    """Heights at every step; the floor pushes with k * depth - c * speed, never pulls."""
    y, v, heights = height, 0.0, []
    for _ in range(int(round(seconds / dt))):
        force = -mass * G
        if y < 0:
            force += max(0.0, -k * y - c * v)
        v += dt * force / mass
        y += dt * v
        heights.append(y)
    return np.array(heights)


def first_bounce(heights):
    """The highest point after the ball first leaves the floor."""
    left = np.flatnonzero((heights[:-1] < 0) & (heights[1:] >= 0))
    return heights[left[0] + 1:].max() if len(left) else float("nan")


if __name__ == "__main__":
    for k in (1e3, 1e4, 1e5):
        heights = drop(k)
        theory = (G + np.sqrt(G * G + 2 * k * G)) / k              # k d^2 / 2 = m g (1 + d)
        print(f"k = {k:7,.0f} N/m: sinks {-heights.min() * 100:4.1f} cm (energy balance "
              f"{theory * 100:4.1f}); bounces back to {first_bounce(heights):.3f} m")
