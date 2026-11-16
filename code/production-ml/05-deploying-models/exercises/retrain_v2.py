"""Exercise 5: retrain on the serving store's card_orders_24h v2 instead of refusing the promotion."""
from deploy import FeatureStore, FeatureView, cost, ev, fs, matrix, o, train_version

serving = FeatureStore(".lab-cache/production-ml/fs05-ex5")
for view in fs.views.values():
    serving.register(view)
serving.register(FeatureView("card_orders_24h", "card_id", 86_400, kind="any", version=2))
serving.ingest(ev)
test = (o.day >= 270).to_numpy()
for name, store in (("trained and served on v1", fs), ("trained and served on v2", serving)):
    model, m = train_version(["card_orders_24h"], store=store)
    p = model.predict_proba(matrix(o, ["card_orders_24h"], store)[m["columns"]])[:, 1]
    print(f"{name}: validation AUC {m['val_auc']}, ${m['val_cost']}, "
          f"test ${cost(p, test, m['threshold']):,.0f} per 1,000, threshold {m['threshold']}")
