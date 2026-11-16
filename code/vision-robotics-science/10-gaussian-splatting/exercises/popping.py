"""Exercise 4: one sort per image, by the depth of the centres, against the true order at each
pixel. Two long splats cross like an X seen from above: the red one tilts away to the right,
the blue one towards, both of opacity 0.8. The share of the 32 columns where the centres'
order is wrong, and how much one image changes when the blue centre passes the red one."""
import _load  # noqa: F401
import numpy as np

A = 0.8
RED, BLUE, SKY = np.array([0.85, 0.25, 0.2]), np.array([0.2, 0.45, 0.85]), np.array([0.75, 0.82, 0.92])
u = np.arange(32) + 0.5


def over(front, back):
    return A * front + (1 - A) * (A * back + (1 - A) * SKY)


def images(zb):
    """The truth (each column in its own order) and one sort by centre depth (red at 4 m)."""
    truth = np.where((4.00 + 0.02 * (u - 16) < zb - 0.02 * (u - 16))[:, None], over(RED, BLUE), over(BLUE, RED))
    return truth, np.tile(over(RED, BLUE) if 4.00 < zb else over(BLUE, RED), (32, 1))


for zb in (3.90, 3.99, 4.01, 4.20):
    truth, once = images(zb)
    wrong = np.abs(truth - once).max(1) > 1e-9
    print(f"blue centre at {zb:.2f} m: order wrong in {wrong.sum()} of 32 columns, by {np.abs(truth - once).max():.2f}")
(t1, s1), (t2, s2) = images(3.99), images(4.01)
moved, jump = np.abs(t1 - t2).max(1), np.abs(s1 - s2).max(1)
print(f"from 3.99 to 4.01 m the true image changes in {(moved > 1e-9).sum()} columns;"
      f" the sorted one in {(jump > 1e-9).sum()}, by {jump.max():.2f}")
