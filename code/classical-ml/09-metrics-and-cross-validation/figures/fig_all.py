"""ROC and PR at three prevalences, measures against threshold, and the nested table."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s02_confusion import scored  # noqa: E402
from s03_precision import report  # noqa: E402
from s05_roc import roc  # noqa: E402
from s06_prevalence import precision_recall  # noqa: E402

OUT = ROOT / "figdata/classical-ml/09-metrics-and-cross-validation"
OUT.mkdir(parents=True, exist_ok=True)
for name, prevalence in (("p500", 0.5), ("p050", 0.05), ("p005", 0.005)):
    y, score = scored(prevalence, n=40000)
    fpr, tpr = roc(y, score)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 300).astype(int))
    with open(OUT / f"roc_{name}.csv", "w") as f:
        f.write("fpr,tpr\n")
        for a, b in zip(fpr[keep], tpr[keep], strict=True):
            f.write(f"{a:.4f},{b:.4f}\n")
    precision, recall = precision_recall(y, score)
    picks = sorted({int(np.searchsorted(recall, r)) for r in np.linspace(0.02, 1, 50)})
    with open(OUT / f"pr_{name}.csv", "w") as f:
        f.write("recall,precision\n")
        for i in picks:
            f.write(f"{recall[i]:.4f},{precision[i]:.4f}\n")
y, score = scored()
with open(OUT / "threshold.csv", "w") as f:
    f.write("t,precision,recall,f1\n")
    for t in np.logspace(-2.6, -0.3, 30):
        p, r, g = report(y, score >= t)
        f.write(f"{t:.5f},{p:.4f},{r:.4f},{g:.4f}\n")
rows = (Path(__file__).resolve().parents[1] / "outputs/s12_nested.txt").read_text().splitlines()[2:]
with open(OUT / "nested.csv", "w") as f:
    f.write("size,plain,nested\n")
    for row in rows:
        f.write(",".join(row.split()) + "\n")
