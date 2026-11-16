"""Temporal validation. Train on year 1 at sites A and B; test on year 2, when site A has
adopted site B's guideline and tests fewer patients. The same patients come back, so the test
keeps only patients the training never saw."""
import evaluate
import records

year1 = records.join(*(records.records(s, 3000, seed=0) for s in "AB"))
year2 = records.join(records.records("A", 3000, seed=0, year=2, policy=(-1.5, 1.5)),
                     records.records("B", 3000, seed=0, year=2))
train = evaluate.by_patient(year1)
new = ~evaluate.by_patient(year2)                       # the same 20 % of patients
model = evaluate.model(year1, train)
for name, r, keep in (("year 1, held out", year1, ~train), ("year 2", year2, new)):
    p = evaluate.risk(model, r)
    for site in "AB":
        at = keep & (r["site"] == site)
        print(f"{name:16s} site {site}: AUC {evaluate.auc(r['label'][at], p[at]):.3f}, "
              f"predicted {p[at].mean():.3f}, recorded {r['label'][at].mean():.3f}")
