"""Exercise 7: the shipped model's own probability of a record, exp(sum of its fields' log p), as
a flag for the records that are wrong."""
from _load import load
from docs import FIELDS
from service import serve

S08 = load("s08_report.py")
model, test = S08["model"], S08["test"]
out = serve(model, [t for t, _, _ in test], rounds=0)
rows = sorted((sum(lp for _, lp in answers.values()), any(rec[f] != r[f] for f in FIELDS))
              for (rec, _, answers), (_, r, _) in zip(out, test, strict=True) if rec)
wrong = sum(w for _, w in rows)
print(f"{len(rows)} returned records, {wrong} with a wrong field")
for k in (5, 10, 25, 50, 100):
    print(f"the {k:3d} least sure: {sum(w for _, w in rows[:k]):2d} wrong; "
          f"record probability below {2.718281828 ** rows[k - 1][0]:.3f}")
ranks = [i for i, (_, w) in enumerate(rows) if w]
print(f"ranks of the wrong records among the least sure: {ranks}")
