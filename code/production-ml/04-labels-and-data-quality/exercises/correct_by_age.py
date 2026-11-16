"""Exercise 1: divide the observed rate of each week by the share of frauds known at that age."""
import numpy as np
import pandas as pd
from labels import world

w, o, _ = world()
today = 300
old = o[(o.chargeback == 1) & (o.day < today - 120)]
delays = np.sort(old.label_day - old.day)
past = o[o.day < today]
known = w.labels_known_at(today)[past.index]
age = today - past.day  # whole days; the order sits somewhere inside its day
seen = np.searchsorted(delays, age - 0.5, side="right") / len(delays)
weeks = (today - 1 - past.day) // 7
frame = pd.DataFrame({"observed": known, "true": past.is_fraud, "F": seen})
t = frame.groupby(weeks).mean()
t.index.name = "weeks old"
t["known"] = frame.groupby(weeks)["observed"].sum()
t["corrected"] = t.observed / t.F
print(t.head(6).round(4).to_string())
print("F at 14 days:", round(float(np.searchsorted(delays, 14, side="right") / len(delays)), 3))
