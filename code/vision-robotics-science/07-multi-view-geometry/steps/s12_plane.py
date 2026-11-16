"""A degenerate scene: every point on one wall. The eight-point equations no longer
pin down F: the smallest singular values of the stacked equations
(Hartley-normalised, divided by the largest), then the error of the estimate on its
own matches and on points off the wall, and the pose it gives."""
import geometry as g
import numpy as np

off_wall = g.two_views(seed=1)
for plane in (False, True):
    v = g.two_views(plane=plane)
    a, b = ((g.homogeneous(uv) @ g.normaliser(uv).T)[:, :2] for uv in (v.uv1, v.uv2))
    sv = np.linalg.svd(g.design(a, b), compute_uv=False)
    F = g.eight_point(v.uv1, v.uv2)
    R, t, _ = g.two_view_pose(g.normalised(v.uv1), g.normalised(v.uv2))
    R_true, t_true = g.relative(*v.cams)
    print(f"{'wall' if plane else 'scene'}: smallest singular values"
          f" {' '.join(f'{x:.1e}' for x in sv[-4:] / sv[0])}")
    fit = g.epipolar_error(F, v.uv1, v.uv2).mean()
    off = g.epipolar_error(F, off_wall.uv1, off_wall.uv2).mean()
    print(f"   error {fit:.2f} pixels on the matches, {off:.1f} off the wall")
    turn = np.degrees(np.arccos(abs(t @ t_true) / np.linalg.norm(t_true)))
    print(f"   the pose: rotation off by {g.angle(R, R_true):.1f} degrees,"
          f" t by {turn:.0f} degrees")
