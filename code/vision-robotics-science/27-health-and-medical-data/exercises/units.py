"""Exercise 5: glucose converted to mmol/L everywhere before training, beside s04's model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import evaluate  # noqa: E402
import records  # noqa: E402

a, b, c = (records.records(s, 3000, seed=0) for s in "ABC")


def mmol(r):
    in_mg = records.SITES[r["site"][0]]["unit"] == "mg/dL"
    return dict(r, glucose=r["glucose"] / (18.0 if in_mg else 1.0))


for name, fix in (("as written", lambda r: r), ("one unit", mmol)):
    ab, cc = records.join(fix(a), fix(b)), fix(c)
    train = evaluate.by_patient(ab)
    model = evaluate.model(ab, train)
    p, q = evaluate.risk(model, ab), evaluate.risk(model, cc)
    print(f"{name:10s}: held out {evaluate.auc(ab['label'][~train], p[~train]):.3f}; site C "
          f"{evaluate.auc(cc['label'], q):.3f}, predicted {q.mean():.3f}, "
          f"recorded {cc['label'].mean():.3f}")
