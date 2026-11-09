"""Figures: the AUC ladder, the base rate along the file, PR curves of the models, and profit against threshold."""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "steps"))
OUT = ROOT.parents[2] / "figdata/classical-ml/12-project-an-end-to-end-tabular-classifier"
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402
from s01_table import campaign  # noqa: E402
from s09_models import FINAL, models  # noqa: E402
from s10_threshold import GRID, fitted, profit_per_thousand  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow([round(float(v), 4) for v in row])


def printed(step, pattern):
    return float(re.search(pattern, (ROOT / "outputs" / f"{step}.txt").read_text(encoding="utf8")).group(1))


write("ladder.csv", ["id", "auc"], [
    (1, printed("s02_naive", r"AUC ([\d.]+)")), (2, printed("s04_pipeline", r"AUC ([\d.]+)")),
    (3, printed("s06_sentinel", r"flag and days\s+AUC ([\d.]+)")),
    (4, printed("s07_in_time", r"folds in time .*mean ([\d.]+)")),
    (5, printed("s08_audit", r"without them .*mean ([\d.]+)")), (6, printed("s11_one_look", r"test AUC ([\d.]+)")),
])
y = campaign()["y"].to_numpy()
parts = np.array_split(y, 40)
write("base_rate.csv", ["row", "share"], [(i * 1000 + 500, part.mean()) for i, part in enumerate(parts)])
model, choose, last = fitted()
from s06_sentinel import with_flag  # noqa: E402
from s09_models import split  # noqa: E402

fit, _, _ = split(with_flag(campaign()))
for name, (pipe, rows) in models().items():
    if name == "SVM, defaults":
        continue
    part = fit.iloc[-rows:]
    pipe.fit(part[FINAL], part["y"])
    svm = name.startswith("SVM")
    score = pipe.decision_function(choose[FINAL]) if svm else pipe.predict_proba(choose[FINAL])[:, 1]
    precision, recall, _ = precision_recall_curve(choose["y"], score)
    keep = np.linspace(0, len(recall) - 1, 120).astype(int)
    tag = name.split(",")[0].split()[0].lower().replace("-", "")
    write(f"pr_{tag}.csv", ["recall", "precision"], np.c_[recall[keep], precision[keep]])
rows = []
for part in (choose, last):
    yy, pp = part["y"].to_numpy(), model.predict_proba(part[FINAL])[:, 1]
    rows.append([profit_per_thousand(yy, pp, t) for t in GRID])
write("profit.csv", ["threshold", "validation", "test"], np.c_[GRID, rows[0], rows[1]])
