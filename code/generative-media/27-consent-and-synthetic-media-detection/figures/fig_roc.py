"""Chart data: the ROC curve of the detector trained on the GAN vocoder, on its own generator's
test clips and on two it never saw (s04): true-positive rate at 21 false-positive rates."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from detect import clips, detector, labelled, scores  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
model, _ = detector("gan")
grid, cols = np.linspace(0, 1, 21), {}
for name in ("gan", "codec", "griffin-lim"):
    x, y = labelled([clips(name, "test")])
    fpr, tpr, _ = roc_curve(y.numpy(), scores(model, x).numpy())
    cols[name] = np.interp(grid, fpr, tpr)
with open(OUT / "roc.csv", "w", encoding="utf8") as f:
    f.write("fpr,gan,codec,griffin\n")
    for i, g in enumerate(grid):
        values = ",".join(f"{cols[n][i]:.3f}" for n in ("gan", "codec", "griffin-lim"))
        f.write(f"{g:.2f},{values}\n")
