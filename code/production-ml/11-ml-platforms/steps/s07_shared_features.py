from collections import defaultdict

from lab.featurestore import FeatureStore, FeatureView
from lab.shopworld import events, make_world

DECLARED = [  # what each model's code computes
    # model         name                   entity       window  event       aggregate
    #                                                   (h)
    ("order_risk",    "card_orders_24h",     "card_id",   24,    "order",    "count"),
    ("order_risk",    "device_orders_24h",   "device_id", 24,    "order",    "count"),
    ("takeover",      "device_orders_24h",   "device_id", 24,    "order",    "count"),
    ("takeover",      "user_logins_1h",      "user_id",   1,     "login",    "count"),
    ("new_account",   "card_declined_1h",    "card_id",   1,     "declined", "count"),
    ("promo_abuse",   "orders_per_card_day", "card_id",   "day", "order",    "count"),
    ("promo_abuse",   "user_spend_7d",       "user_id",   168,   "order",    "sum amt"),
    ("returns",       "user_spend_7d",       "user_id",   720,   "order",    "sum amt"),
    ("churn",         "user_logins_30d",     "user_id",   720,   "login",    "count"),
    ("recs",          "user_orders_30d",     "user_id",   720,   "order",    "count"),
    ("review_spam",   "user_orders_30d",     "user_id",   720,   "order",    "count"),
    ("demand",        "item_units_7d",       "item_id",   168,   "order",    "sum qty"),
    ("search_rank",   "item_clicks_7d",      "item_id",   168,   "click",    "count"),
    ("delivery_time", "postcode_orders_1h",  "postcode",  1,     "order",    "count"),
]

by_name, by_what = defaultdict(set), defaultdict(set)
for _model, name, entity, window, event, agg in DECLARED:
    by_name[name].add((entity, window, event, agg))
    by_what[(entity, event, agg)].add((name, window))
print(f"{len(DECLARED)} declarations, {len(by_name)} names")
for name, defs in by_name.items():
    if len(defs) > 1:
        print(f"one name, {len(defs)} definitions: {name}: windows",
              " and ".join(f"{d[1]} h" for d in sorted(defs, key=str)))
for what, names in by_what.items():
    if len({n for n, _ in names}) > 1:
        listed = ", ".join(n for n, _ in sorted(names, key=str))
        print(f"one idea, {len(names)} names: {listed}",
              f"({what[1]}s by {what[0]}, {what[2]})")

w = make_world(seed=0)
o = w.orders
store = FeatureStore(".lab-cache/production-ml/fs11-shared")
store.register(FeatureView("card_orders_24h", "card_id", 86_400))
store.ingest(events(w))
risk = store.get_historical(o, ["card_orders_24h"])["card_orders_24h"].to_numpy()
by_day = o.sort_values("ts").groupby(["card_id", "day"])
promo = by_day.cumcount().sort_index().to_numpy()  # earlier orders, same calendar day
differ = risk != promo
print(f"card_orders_24h against orders_per_card_day on {len(o):,} orders: differ on "
      f"{differ.mean():.1%}")
for label, rows in (("good orders", o.is_fraud == 0), ("frauds", o.is_fraud == 1)):
    r = rows.to_numpy()
    print(f"  {label:11s} mean {risk[r].mean():.3f} against {promo[r].mean():.3f}, "
          f"differ on {differ[r].mean():.1%}")
