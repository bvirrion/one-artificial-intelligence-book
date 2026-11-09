"""The top eigenvalue against the step at two learning rates, and the angle to the
max-margin direction against the step, as CSVs."""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s06_edge import edge  # noqa: E402
from s12_margin import descend, svm  # noqa: E402

OUT = HERE.parents[2] / "figdata/deep-learning" / HERE.name

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (_, slow), (_, fast) = edge(0.2), edge(0.4)
    rows = [f"{s},{a:.4f},{b:.4f}" for (s, a), (_, b) in zip(slow, fast, strict=True)]
    (OUT / "edge.csv").write_text("step,lr02,lr04\n" + "\n".join(rows) + "\n", encoding="utf8")
    best = svm()
    checks = sorted({round(10 ** (k / 8)) for k in range(0, 49)})
    lines = []
    for t, w in sorted(descend(set(checks)).items()):
        cos = w @ best / (np.linalg.norm(w) * np.linalg.norm(best))
        lines.append(f"{t},{math.degrees(math.acos(min(1.0, cos))):.5f}")
    (OUT / "angle.csv").write_text("t,angle\n" + "\n".join(lines) + "\n", encoding="utf8")
