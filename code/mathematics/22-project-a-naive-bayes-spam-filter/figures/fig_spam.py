"""Data for the charts: the alpha sweep, the reliability of the posteriors, and padding."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s05_numbers import report, setup  # noqa: E402
from s08_logs import classify_log  # noqa: E402
from s11_posterior import posterior_spam  # noqa: E402

with open(OUT / "alpha.csv", "w") as f:
    f.write("alpha,accuracy,flagged_right,caught\n")
    for alpha in np.logspace(-3, 1, 17):
        r = report(*setup(alpha), classify=classify_log)
        f.write(f"{alpha:.5f},{r['accuracy']:.4f},{r['flagged and right']:.4f},{r['caught']:.4f}\n")

model, test_messages, test_labels = setup()
p = np.array([posterior_spam(model, m) for m in test_messages])
spam = np.array([label == "spam" for label in test_labels])
edges = np.linspace(0, 1, 11)
with open(OUT / "reliability.csv", "w") as f:
    f.write("predicted,observed,count\n")
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        inside = (p >= low) & (p <= high if high == 1 else p < high)
        if inside.sum():
            f.write(f"{p[inside].mean():.4f},{spam[inside].mean():.4f},{inside.sum()}\n")

ham_words = sorted(model["vocab"], key=lambda w: model["prob"]["ham"][w] / model["prob"]["spam"][w])[::-1][:5]
spam_messages = [m for m, label in zip(test_messages, test_labels, strict=True) if label == "spam"]
with open(OUT / "padding.csv", "w") as f:
    f.write("k,caught\n")
    for k in range(21):
        rng = np.random.default_rng(14)
        padded = [m + " " + " ".join(rng.choice(ham_words, size=k)) for m in spam_messages]
        f.write(f"{k},{np.mean([classify_log(model, m) == 'spam' for m in padded]):.4f}\n")
