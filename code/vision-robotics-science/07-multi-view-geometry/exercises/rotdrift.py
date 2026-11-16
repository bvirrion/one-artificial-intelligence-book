"""Exercise 7: why the chained rotation of s10 does not drift. The same 20 scenes and five
views, chaining the rotations of neighbouring pairs, with each view's pixels shared by its two
pairs (as in s10) and with fresh noise drawn for every pair."""
import _load  # noqa: F401
import numpy as np
from geometry import angle, in_first_frame, normalised, two_view_pose, views

STEPS = (0.0, 0.5, 1.0, 1.5, 2.0)
shared, fresh = [], []
for seed in range(20):
    pts, cams, uvs = views(steps=STEPS, seed=seed)
    true = in_first_frame(cams)
    rng = np.random.default_rng(100 + seed)
    for kind, out in (("shared", shared), ("fresh", fresh)):
        R_w, row = np.eye(3), []
        for i in range(4):
            if kind == "shared":
                a, b = uvs[i], uvs[i + 1]
            else:
                a, b = (cams[j].project(pts)[0] + rng.normal(0, 0.5, (50, 2))
                        for j in (i, i + 1))
            R, _, _ = two_view_pose(normalised(a), normalised(b))
            R_w = R @ R_w
            row.append(angle(R_w, true[i + 1][0]))
        out.append(row)
for kind, out in (("shared pixels", shared), ("fresh noise per pair", fresh)):
    print(f"{kind}: rotation off at views 2-5 by"
          f" {np.round(np.median(out, 0), 2).tolist()} degrees (median of 20)")
