"""Calibration: error per iteration of Gauss-Newton and of the damped method from a bad start,
and every corner's residual after refinement (CSV)."""
import contextlib
import io
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name


def load(step):
    text = (HERE / "steps" / step).read_text(encoding="utf8")
    names = {}
    exec(text[:text.index("\nviews = make_views")], names)
    return names


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    s = load("s12_damping.py")
    views = s["make_views"](8)
    Hs = [s["homography"](s["BOARD"][:, :2], uv) for uv in views]
    guess = np.array([[3000.0, 0.0, 320.0], [0.0, 3000.0, 240.0], [0.0, 0.0, 1.0]])
    start = np.concatenate([[3000.0, 3000.0, 320.0, 240.0],
                            *[np.concatenate(s["pose"](guess, H)) for H in Hs]])
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        s["gauss_newton"](start, views, steps=7)
        final = s["levenberg_marquardt"](start, views)
    errors = [float(line.split()[-1]) for line in printed.getvalue().splitlines()]
    gn, damped = [s["rms"](start, views), *errors[:7]], [s["rms"](start, views), *errors[7:]]
    rows = [(i, gn[i] if i < len(gn) else np.nan, damped[i]) for i in range(len(damped))]
    with open(OUT / "convergence.csv", "w", encoding="utf8") as f:
        f.write("step,gauss_newton,damped\n")
        f.writelines(f"{i},{'nan' if np.isnan(a) else f'{a:.4f}'},{b:.4f}\n" for i, a, b in rows)
    r = s["residuals"](final, views).reshape(-1, 2)
    with open(OUT / "residuals.csv", "w", encoding="utf8") as f:
        f.write("du,dv\n")
        f.writelines(f"{a:.4f},{b:.4f}\n" for a, b in r)
