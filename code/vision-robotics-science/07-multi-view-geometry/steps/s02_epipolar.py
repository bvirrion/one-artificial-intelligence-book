"""The epipolar constraint with the true relative pose: the distance of each match in view
2 to the epipolar line of its point in view 1, exact and with noise; then with poses one
degree off."""
import numpy as np
from geometry import K, epipolar_error, essential, relative, two_views
from scipy.spatial.transform import Rotation

Ki = np.linalg.inv(K)
R, t = relative(*two_views().cams)
poses = {"true pose": R}
for axis in "xy":
    turn = Rotation.from_euler(axis, 1, degrees=True).as_matrix()
    poses[f"turned 1 degree about {axis}"] = turn @ R
for noise in (0.0, 0.5):
    v = two_views(noise=noise)
    for name, R_ in poses.items():
        F = Ki.T @ essential(R_, t) @ Ki                     # the same constraint in pixels
        print(f"noise {noise}, {name:>23}: median distance to the epipolar line"
              f" {np.median(epipolar_error(F, v.uv1, v.uv2)):.2g} pixels")
