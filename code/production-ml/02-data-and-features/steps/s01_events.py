from lab.shopworld import events, make_world

w = make_world(seed=0)
ev = events(w)  # the log the orders table was built from
print(f"{len(ev):,} events:", ev.kind.value_counts().to_dict())
fraud = w.orders[w.orders.kind == 1]
burst = fraud.card_id.value_counts().index[0]  # the stolen card with the most orders
mine = ev[ev.card_id == burst]
print(f"card {burst}: {len(mine)} events")
cols = ["ts", "kind", "card_id", "device_id", "order_id"]
print(mine[cols].head(12).to_string(index=False))
