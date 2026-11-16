"""Ch. 7's charts: epipolar lines on the second view of s01's scene, RANSAC draws against the
outlier share (formula and simulation), and the cameras' drift along five views before and after
bundle adjustment, read from the captured outputs of s10 and s11."""
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
sys.path.insert(0, str(HERE / "steps"))


def drift(stem):
    text = (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")
    return [int(m) for m in re.findall(r"position off by +(\d+) mm", text)]


if __name__ == "__main__":
    from geometry import K, essential, relative, two_views
    OUT.mkdir(parents=True, exist_ok=True)
    v = two_views()
    Ki = np.linalg.inv(K)
    F = Ki.T @ essential(*relative(*v.cams)) @ Ki
    rows = ["k,u1,v1,u2,v2,left,right"]
    for k in range(0, 50, 6):
        a, b, c = F @ np.r_[v.uv1[k], 1.0]                    # a u + b v + c = 0 in view 2
        rows.append(f"{k},{v.uv1[k][0]:.2f},{v.uv1[k][1]:.2f},{v.uv2[k][0]:.2f},"
                    f"{v.uv2[k][1]:.2f},{-c / b:.2f},{-(c + a * 640) / b:.2f}")
    (OUT / "epilines.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    lines = ["u,v"]                                          # each line from u = 0 to 640
    for row in rows[1:]:
        left, right = row.split(",")[-2:]
        lines += [f"0,{left}", f"640,{right}", "nan,nan"]
    (OUT / "lines.csv").write_text("\n".join(lines) + "\n", encoding="utf8")
    rng = np.random.default_rng(0)
    rows = ["outliers,formula,simulated"]
    for out in np.arange(0.05, 0.625, 0.05):
        p = (1 - out) ** 8
        formula = np.log(0.01) / np.log(1 - p)
        first = rng.geometric(p, 4000)                       # draws until the first clean one
        rows.append(f"{out:.2f},{formula:.1f},{np.percentile(first, 99):.1f}")
    (OUT / "ransac.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    rows = ["view,chained,bundle"]
    for i, (a, b) in enumerate(zip(drift("s10_chain"), drift("s11_bundle"), strict=True)):
        rows.append(f"{i + 1},{a},{b}")
    (OUT / "drift.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
