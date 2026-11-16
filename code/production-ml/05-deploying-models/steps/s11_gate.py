import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.featurestore import FeatureStore, FeatureView
from lab.shopworld import events, features, make_world
from sklearn.metrics import roc_auc_score

w = make_world(seed=0)
o, y = w.orders, w.orders.is_fraud.to_numpy()
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
train, val = (o.day < 240).to_numpy(), o.day.between(240, 269).to_numpy()
fs = FeatureStore(".lab-cache/production-ml/fs05")
for view in (FeatureView("card_orders_24h", "card_id", 86_400),
             FeatureView("device_orders_24h", "device_id", 86_400),
             FeatureView("card_declined_1h", "card_id", 3_600, kind="declined"),
             FeatureView("user_logins_1h", "user_id", 3_600, kind="login")):
    fs.register(view)
ev = events(w)  # the event log: logins, declines, orders
fs.ingest(ev)
GRID = np.round(np.arange(0.02, 0.91, 0.02), 2)


def matrix(rows, views, store=fs):
    """The checkout columns and the views' point-in-time values for each order."""
    return pd.concat([features(rows), store.get_historical(rows, views)], axis=1)


def cost(p, rows, t):
    """Per 1,000 orders: $25 per good order blocked, amount + $15 per fraud passed."""
    block, fraud, amount = p[rows] >= t, y[rows] == 1, o.amount.to_numpy()[rows]
    lost = 25 * (block & ~fraud).sum() + ((amount + 15) * (~block & fraud)).sum()
    return 1000 * lost / rows.sum()


def train_version(views):
    """Train on days 0-239, choose the threshold on 240-269, and describe the result."""
    X = matrix(o, views)
    model = lgb.LGBMClassifier(**params).fit(X[train], y[train])
    p = model.predict_proba(X)[:, 1]
    t = float(min(GRID, key=lambda g: cost(p, val, g)))
    weights = hashlib.sha256(model.booster_.model_to_string().encode()).hexdigest()[:12]
    manifest = {"weights": weights, "features": {v: fs.views[v].version for v in views},
                "columns": list(X.columns), "train_days": [0, 239], "threshold": t,
                "val_auc": round(roc_auc_score(y[val], p[val]), 3),
                "val_cost": round(cost(p, val, t))}
    return model, manifest




class Registry:
    """Versions of named models in a directory, <root>/<name>/v<N>/, written once."""

    def __init__(self, root):
        self.root = Path(root)

    def register(self, name, model, manifest):
        """Store a new version and return its number; the same weights keep theirs."""
        for n, old in self.versions(name).items():
            if old["weights"] == manifest["weights"]:
                return n
        n = len(self.versions(name)) + 1
        d = self.root / name / f"v{n}"
        d.mkdir(parents=True)
        model.booster_.save_model(d / "model.txt")
        (d / "manifest.json").write_text(json.dumps(manifest, indent=1))
        return n

    def versions(self, name):
        found = sorted((self.root / name).glob("v*"), key=lambda d: int(d.name[1:]))
        return {int(d.name[1:]): json.loads((d / "manifest.json").read_text())
                for d in found}

    def load(self, name, version):
        d = self.root / name / f"v{version}"
        manifest = json.loads((d / "manifest.json").read_text())
        return lgb.Booster(model_file=d / "model.txt"), manifest

    def set_alias(self, name, alias, version):
        """Point an alias at a version; the old target is kept for undoing."""
        path = self.root / name / "aliases.json"
        aliases = json.loads(path.read_text()) if path.exists() else {}
        old = aliases.get(alias, {}).get("version")
        aliases[alias] = {"version": version, "previous": old}
        path.write_text(json.dumps(aliases, indent=1))

    def aliases(self, name):
        return json.loads((self.root / name / "aliases.json").read_text())

    def resolve(self, name, alias):
        return self.aliases(name)[alias]["version"]

    def promote(self, name, version, store, alias="production"):
        """Move the alias only if the store serves the model's feature versions."""
        _, m = self.load(name, version)
        wrong = {f: (v, store.views[f].version) for f, v in m["features"].items()
                 if store.views[f].version != v}
        if wrong:
            raise ValueError(f"v{version} not promoted: (trained, served) {wrong}")
        self.set_alias(name, alias, version)


reg = Registry(".lab-cache/production-ml/registry05")
champion = reg.register("order-risk", *train_version([]))  # the checkout columns alone
challenger = reg.register("order-risk", *train_version(["card_orders_24h"]))
(reg.root / "order-risk" / "aliases.json").unlink(missing_ok=True)  # start afresh
reg.set_alias("order-risk", "production", champion)
reg.set_alias("order-risk", "shadow", challenger)
week = o[o.day.between(300, 306)]  # a replayed week of checkout traffic
log = pd.DataFrame({"order_id": week.order_id})
for alias in ("production", "shadow"):  # both score every order; only production acts
    booster, m = reg.load("order-risk", reg.resolve("order-risk", alias))
    X = matrix(week, list(m["features"]))[m["columns"]]
    log[f"{alias}_score"] = booster.predict(X)
    log[f"{alias}_block"] = log[f"{alias}_score"] >= m["threshold"]
test = o[o.day >= 270]  # a 95-day canary, read once its labels have matured
canary = np.array([int(hashlib.sha256(str(i).encode()).hexdigest(), 16) % 100 < 5
                   for i in test.order_id])  # 5 % of orders, by a hash of the order id
fraud, amount = test.is_fraud.to_numpy() == 1, test.amount.to_numpy()
per_order = {}
for alias in ("production", "shadow"):
    booster, m = reg.load("order-risk", reg.resolve("order-risk", alias))
    X = matrix(test, list(m["features"]))[m["columns"]]
    block = booster.predict(X) >= m["threshold"]
    per_order[alias] = np.where(block, 25.0 * ~fraud, (amount + 15) * fraud)  # dollars
arms = {"control": per_order["production"][~canary],
        "canary": per_order["shadow"][canary]}
for arm, c in arms.items():
    print(f"{arm:8s} {len(c):6,} orders: ${1000 * c.mean():,.0f} per 1,000 "
          f"(standard error ${1000 * c.std(ddof=1) / np.sqrt(len(c)):,.0f})")
diff = arms["canary"].mean() - arms["control"].mean()
se = np.sqrt(sum(c.var(ddof=1) / len(c) for c in arms.values()))
lo, hi = 1000 * (diff - 1.96 * se), 1000 * (diff + 1.96 * se)
print(f"canary - control: {1000 * diff:+,.0f} dollars per 1,000, "
      f"95 % interval [{lo:+,.0f}, {hi:+,.0f}]")


def gate(version, store):
    """Every check must pass before the alias moves; each reports what it saw."""
    _, new = reg.load("order-risk", version)
    _, old = reg.load("order-risk", reg.resolve("order-risk", "production"))
    served = all(store.views[f].version == v for f, v in new["features"].items())
    shift = log.shadow_block.mean() - log.production_block.mean()
    cheaper = new["val_cost"] < old["val_cost"]
    checks = [("offline: validation cost below production's", cheaper),
              ("features: every trained version is served", served),
              ("shadow: block rate within 1 point of production's", abs(shift) <= 0.01),
              ("canary: not worse than control beyond its interval", lo <= 0)]
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return all(ok for _, ok in checks)


if gate(challenger, fs):
    reg.set_alias("order-risk", "production", challenger)
print("production is", reg.aliases("order-risk")["production"])
