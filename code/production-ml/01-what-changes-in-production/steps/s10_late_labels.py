from lab.shopworld import make_world

w = make_world(seed=0)
o = w.orders
today = 270  # the end of day 269: what the shop knows now
known = w.labels_known_at(today)
past = o.day < today
month = (o.day * 12 // 365)[past]
seen = known[past].groupby(month).mean()
true = o.is_fraud[past].groupby(month).mean()
print(f"on day {today}: chargebacks known {known.sum():,}; frauds that happened "
      f"{o.is_fraud[past].sum():,}")
print("month  true fraud  known so far  share known")
for m in true.index:
    print(f"{m + 1:5d}  {true[m]:10.2%}  {seen[m]:12.2%}  {seen[m] / true[m]:11.0%}")
