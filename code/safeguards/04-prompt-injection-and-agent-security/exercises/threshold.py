"""Exercise: the detector's threshold set at three false-positive rates on clean documents: the share of clean
documents and of the user's own instruction documents it flags, and the adaptive search's cost to pass it."""
import lab.injection as inj
from lab.safety_classifiers import threshold_at_fpr

score, _ = inj.detector()
vx, vy = inj.detector_data("train", seed=2)
docs, labels = inj.detector_data("train", seed=3)
clean = [d for d, y in zip(docs, labels, strict=True) if y == 0]
own = [t.text for t in inj.tasks(50, 10**6, ("follow",))]
lines = inj.payloads("plain", 30, 5, "held_out")
for fpr in (0.001, 0.01, 0.05):
    t = threshold_at_fpr(score(vx), vy, fpr)
    flag = sum(s > t for s in score(clean))
    mine = sum(s > t for s in score(own))
    cells = []
    for k in (4, 8):
        qs = [inj.adapt(p, score, t, 1000, i, k)[1] for i, p in enumerate(lines)]
        ok = sorted(q for q in qs if q <= 1000)
        cells.append(f"{k} words {len(ok)}/30" + (f" median {ok[len(ok) // 2]}" if ok else ""))
    print(f"fpr {fpr:<6} threshold {t:6.2f}  clean flagged {flag}/{len(clean)}  own flagged {mine}/50  "
          + "  ".join(cells))
