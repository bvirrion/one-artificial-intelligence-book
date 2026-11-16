"""Exercise 5: how far each mutant moves the scores, and what a tolerance in the acceptance test would let through."""
import numpy as np
import service as S
from lab.featurestore import FeatureStore, FeatureView
from lab.shopservice import ScoringService
from lab.shopworld import events

reg = S.registry()
want = np.array(S.expected(reg))
threshold = reg.load("order-risk", 1)[1]["threshold"]
v2 = FeatureStore(".lab-cache/production-ml/fs06-v2-ex")
v2.register(FeatureView("card_orders_24h", "card_id", 86_400, kind="any", version=2))
v2.register(S.store.views["card_declined_1h"])
v2.ingest(events(S.w))
stale = FeatureStore(".lab-cache/production-ml/fs06-stale-ex", refresh_s=3600)
for v in S.VIEWS:
    stale.register(S.store.views[v])
stale.ingest(events(S.w))
services = {"clean": ScoringService(reg, "order-risk", S.store),
            "time zone": ScoringService(reg, "order-risk", S.store, fault="utc_hour"),
            "leaky window": ScoringService(reg, "order-risk", S.store, fault="leaky_window"),
            "feature version": ScoringService(reg, "order-risk", v2),
            "stale store": ScoringService(reg, "order-risk", stale)}
TOLS = (1e-12, 1e-6, 1e-3, 1e-2)
print("service           max |diff|  median |diff|  decisions changed  " + "  ".join(f"> {t:g}" for t in TOLS))
for name, svc in services.items():
    got = np.array([svc.score(order)["score"] for order in S.ORDERS])
    diff = np.abs(got - want)
    flips = int(((got >= threshold) != (want >= threshold)).sum())
    over = "  ".join(f"{int((diff > t).sum()):>{len(f'> {t:g}')}}" for t in TOLS)
    print(f"{name:16s}  {diff.max():10.6f}  {np.median(diff):13.6f}  {flips:17d}  {over}")
