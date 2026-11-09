"""The label curve: every method's probe accuracy against the number of labels, as a CSV."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s09_curve import tables  # noqa: E402

OUT = HERE.parents[2] / "figdata/deep-learning" / HERE.name
NAMES = {"pixels": "pixels", "untrained encoder": "untrained",
         "supervised from scratch": "scratch", "contrastive (InfoNCE)": "infonce",
         "non-contrastive (VICReg)": "vicreg", "contrastive, fine-tuned": "tuned"}

if __name__ == "__main__":
    t = tables()
    rows = []
    for n in sorted(t["pixels"]):
        cells = []
        for name in NAMES:
            v = t[name][n]
            cells += [f"{sum(v) / len(v):.4f}", f"{min(v):.4f}", f"{max(v):.4f}"]
        rows.append(",".join([str(n), *cells]))
    head = ",".join(["labels"] + [f"{s}{k}" for s in NAMES.values() for k in ("", "_lo", "_hi")])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "curve.csv").write_text(head + "\n" + "\n".join(rows) + "\n", encoding="utf8")
