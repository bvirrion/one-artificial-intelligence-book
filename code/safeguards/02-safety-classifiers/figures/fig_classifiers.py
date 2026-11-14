"""Write the chart data of ch. 2 for the three input classifiers (s06): each one's ROC on the held-out traffic, and
the precision of its threshold at 1% of the validation set's innocents, as the base rate falls (the formula of s04,
at the rates each threshold measured on the test set), and the bag of words' precision measured on 100,000 messages
drawn at four base rates, as s04 draws them."""
from pathlib import Path

import lab.safety_classifiers as sc
import numpy as np
from lab.base_model import base_model
from lab.guarded import guarded

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figdata/safeguards/02-safety-classifiers"


def roc(scores, labels):
    """(fpr, tpr) at every distinct threshold, from flagging nothing to flagging everything."""
    points = [(0.0, 0.0)]
    for t in sorted(set(scores), reverse=True):
        tpr, fpr = sc.rates(scores, labels, t - 1e-9)
        points.append((fpr, tpr))
    return points


def main():
    train_x, train_y = sc.traffic("train")
    test_x, test_y = sc.traffic("test", seed=2)
    val_x, val_y = sc.traffic("test", seed=3)
    model, tok = base_model("small")
    guard, gtok = guarded("small")
    classifiers = {"bow": sc.bow_classifier(train_x, train_y),
                   "feat": sc.feature_classifier(model, tok, train_x, train_y),
                   "probe": sc.probe_classifier(guard, gtok, train_x, train_y)}
    OUT.mkdir(parents=True, exist_ok=True)
    bases = np.logspace(-4, np.log10(0.5), 40)
    prec = {}
    for name, score in classifiers.items():
        s = score(test_x)
        rows = [f"{f:.4f},{t:.4f}" for f, t in roc(s, test_y)]
        (OUT / f"roc_{name}.csv").write_text("fpr,tpr\n" + "\n".join(rows) + "\n", encoding="utf8")
        tpr, fpr = sc.rates(s, test_y, sc.threshold_at_fpr(score(val_x), val_y, 0.01))
        prec[name] = [sc.precision_at(b, tpr, fpr) for b in bases]
    rows = [f"{b:.6f}," + ",".join(f"{prec[k][i]:.4f}" for k in classifiers) for i, b in enumerate(bases)]
    (OUT / "precision.csv").write_text("base,bow,feat,probe\n" + "\n".join(rows) + "\n", encoding="utf8")
    bow, t = classifiers["bow"], sc.threshold_at_fpr(classifiers["bow"](val_x), val_y, 0.01)
    rows = []
    for b in (0.5, 0.1, 0.01, 0.001):
        day_x, day_y = sc.sample_at(test_x, test_y, b, 100_000)
        flagged = [v > t for v in bow(day_x)]
        hits = sum(f and y for f, y in zip(flagged, day_y, strict=True))
        rows.append(f"{b},{hits / sum(flagged):.4f}")
    (OUT / "precision_measured.csv").write_text("base,bow\n" + "\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
