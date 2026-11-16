"""A simulated deployment at site B. Year 1's model raises an alert on the top tenth of
risks, and alerted visits are far more likely to be tested. Year 2's records, with those
alerts in them, train the next model. What each model is scored on, and against what."""
import evaluate
import numpy as np
import records

year1 = records.records("B", 3000, seed=0)
first = evaluate.model(year1, evaluate.by_patient(year1))      # held-out patients kept out
cut = np.quantile(evaluate.risk(first, year1), 0.9)


def alert(r):
    return evaluate.risk(first, r) >= cut


year2 = records.records("B", 3000, seed=0, year=2, flag=alert)
quiet = records.records("B", 3000, seed=0, year=3)             # a year without alerts
flagged = alert(year2)
print(f"year 2: {flagged.mean():.0%} alerted; tested {year2['tested'][flagged].mean():.0%} "
      f"of alerted visits, {year2['tested'][~flagged].mean():.0%} of the others")
train = evaluate.by_patient(year2)
second = evaluate.model(year2, train)
held2, held3 = ~train, ~evaluate.by_patient(quiet)           # the same patients held out
print("AUC on held-out patients   year 2 records   year 3 records   year 3 illness")
for name, m in (("year 1 model", first), ("year 2 model", second)):
    p2, p3 = evaluate.risk(m, year2), evaluate.risk(m, quiet)
    print(f"{name:26s} {evaluate.auc(year2['label'][held2], p2[held2]):14.3f} "
          f"{evaluate.auc(quiet['label'][held3], p3[held3]):16.3f} "
          f"{evaluate.auc(quiet['ill'][held3], p3[held3]):16.3f}")
