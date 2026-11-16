"""Exercise 6: trained on the reference standard (every visit tested) against the record."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import evaluate  # noqa: E402
import records  # noqa: E402

ab = records.join(*(records.records(s, 3000, seed=0) for s in "AB"))
c = records.records("C", 3000, seed=0)
train = evaluate.by_patient(ab)
for target in ("label", "ill"):
    q = evaluate.risk(evaluate.model(ab, train, target=target), c)
    print(f"trained on {target:5s}: site C against illness {evaluate.auc(c['ill'], q):.3f}, "
          f"against the record {evaluate.auc(c['label'], q):.3f}; mean risk {q.mean():.3f} "
          f"(ill {c['ill'].mean():.3f})")
