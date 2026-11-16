import pandas as pd
from lab.shopworld import make_world

w = make_world(seed=0)
o = w.orders
today = 300  # the morning of day 300: what the shop knows
past = o.day < today
known = w.labels_known_at(today)  # 1 if the chargeback has arrived by today
weeks = (today - 1 - o.day[past]) // 7  # 0 = the last seven days
rates = pd.DataFrame({"observed": known[past], "true": o.is_fraud[past]})
table = rates.groupby(weeks).mean()
table.index.name = "weeks old"
print(table.head(9).map("{:.2%}".format).to_string())
old = past & (o.day < today - 60)
print(f"orders older than 60 days: observed {known[old].mean():.2%}, "
      f"true {o.is_fraud[old].mean():.2%}")
