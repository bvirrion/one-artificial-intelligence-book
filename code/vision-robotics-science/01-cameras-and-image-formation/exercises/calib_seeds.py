"""Exercise 6: how far the focal length lands from the truth, over 20 seeds, for 3, 8 and 20 views."""
import numpy as np
from _load import load

for n in (3, 8, 20):
    closed, refined, rms = [], [], []
    for seed in range(20):
        s = load("s11_calibrate.py")
        s["make_views"].__globals__["rng"] = np.random.default_rng(seed)
        views = s["make_views"](n)
        Hs = [s["homography"](s["BOARD"][:, :2], uv) for uv in views]
        K0 = s["closed_form"](Hs)
        start = np.concatenate([K0[[0, 1, 0, 1], [0, 1, 2, 2]],
                                *[np.concatenate(s["pose"](K0, H)) for H in Hs]])
        final = s["gauss_newton"](start, views)
        closed.append(K0[0, 0] - 500)
        refined.append(final[0] - 500)
        rms.append(s["rms"](final, views))
    print(f"{n:2d} views: fx error, closed form: mean {np.mean(closed):+.2f}, sd {np.std(closed):.2f};"
          f" refined: mean {np.mean(refined):+.2f}, sd {np.std(refined):.2f};"
          f" reprojection error {np.mean(rms):.3f}")
