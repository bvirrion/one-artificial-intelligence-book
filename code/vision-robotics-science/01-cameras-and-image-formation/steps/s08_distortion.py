import numpy as np
from lab.camera import distort, intrinsics, undistort

K = intrinsics(56.0, (64, 64))
k = (-0.2, 0.05)  # barrel: points far from the centre are pulled in

# The top edge of a square seen straight on: a straight line from corner to corner.
xy = np.stack([np.linspace(-0.5, 0.5, 101), np.full(101, -0.5)], 1)  # normalised coordinates
for name, points in (("pinhole", xy), ("distorted", distort(xy, k))):
    u, v = points[:, 0] * K[0, 0] + K[0, 2], points[:, 1] * K[1, 1] + K[1, 2]
    print(f"{name:9s}: ends at v = {v[0]:.2f} and {v[-1]:.2f}, middle at v = {v[50]:.2f},"
          f" bowed by {v[50] - v[0]:+.2f} pixels")

# Undistortion: find xy with distort(xy) = xy_d. First order, then Newton on the radius.
target = distort(np.array([[0.5, 0.5]]), k)  # the image's corner region, distorted
rd = np.linalg.norm(target)
print(f"corner: undistorted radius {np.sqrt(0.5):.6f}, distorted radius {rd:.6f}")
r1 = rd * (1 - k[0] * rd**2 - k[1] * rd**4)  # first order: flip the correction's sign
print(f"  first order: radius {r1:.6f}, error {abs(r1 - np.sqrt(0.5)) * 56:.3f} pixels")
r = rd
for i in range(1, 6):
    g = r * (1 + k[0] * r**2 + k[1] * r**4) - rd
    r = r - g / (1 + 3 * k[0] * r**2 + 5 * k[1] * r**4)
    print(f"  Newton step {i}: radius {r:.6f}, error {abs(r - np.sqrt(0.5)) * 56:.1e} pixels")
edge = 32 / 56  # the image's edge, in normalised coordinates
grid = np.stack(np.meshgrid(np.linspace(-edge, edge, 9), np.linspace(-edge, edge, 9)), -1)
grid = grid.reshape(-1, 2)
worst = np.abs(undistort(distort(grid, k), k) - grid).max() * 56
print(f"lab undistort on a 9 x 9 grid over the image: worst error {worst:.1e} pixels")
