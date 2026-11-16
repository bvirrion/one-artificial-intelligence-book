"""The shortcut. Site A writes glucose in mg/dL, site B in mmol/L, so one column names the
hospital. Can the features tell A from B, with and without glucose? Then the same visits,
with only the unit changed: what the model predicts for them."""
import evaluate
import numpy as np
import records

a, b, c = (records.records(s, 3000, seed=0) for s in "ABC")
ab = records.join(a, b)
train = np.random.default_rng(0).random(len(ab["label"])) < 0.8
ab["is_a"] = ab["site"] == "A"
without = ("age", "bmi", "symptoms", "heart_rate")
for name, features in (("all five features", records.FEATURES), ("without glucose", without)):
    guess = evaluate.risk(evaluate.model(ab, train, features, target="is_a"), ab, features)
    print(f"telling site A from B, {name}: AUC "
          f"{evaluate.auc(ab['is_a'][~train], guess[~train]):.3f}")
model = evaluate.model(ab, train)
for name, r, scale in (("site B", b, 18.0), ("site C", c, 1 / 18.0)):
    as_written = evaluate.risk(model, r).mean()
    moved = evaluate.risk(model, dict(r, glucose=r["glucose"] * scale)).mean()
    print(f"{name}: recorded {r['label'].mean():.3f}; predicted {as_written:.3f} as written, "
          f"{moved:.3f} with the other unit")
