import hashlib
import json
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter

import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.featurestore import FeatureStore, FeatureView
from lab.shopworld import events, features, make_world
from sklearn.metrics import roc_auc_score

PARAMS = dict(learning_rate=0.1, num_leaves=31, max_bin=63, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
GRID = np.round(np.arange(0.02, 0.91, 0.02), 2)
ROOT = ".lab-cache/production-ml/fs11"
CATALOGUE = {v.name: v for v in (  # the feature catalogue the teams share
    FeatureView("card_orders_24h", "card_id", 86_400),
    FeatureView("device_orders_24h", "device_id", 86_400))}


@dataclass
class Step:
    """One step of a pipeline: the artefacts it reads, those it writes, and how."""
    name: str
    fn: object
    inputs: tuple = ()
    outputs: tuple = ()
    params: dict = field(default_factory=dict)


def world(seed):
    w = make_world(seed=seed)
    return w.orders, events(w)


def build(orders, log):
    """The checkout columns and the catalogue's views, as they were before each
    order."""
    store = FeatureStore(ROOT)
    for view in CATALOGUE.values():
        store.register(view)
    store.ingest(log)
    return pd.concat([features(orders), store.get_historical(orders, list(CATALOGUE))],
                     axis=1)


def labels(orders, kinds):
    return orders.kind.isin(kinds).to_numpy()


def split(orders):
    d = orders.day.to_numpy()
    return d < 240, (d >= 240) & (d < 270), d >= 270


def train(matrix, y, rows, trees):
    return lgb.LGBMClassifier(**PARAMS, n_estimators=trees).fit(matrix[rows], y[rows])


def cost(block, y, amount, blocked_good):
    return blocked_good * (block & ~y).sum() + ((amount + 15) * (~block & y)).sum()


def threshold(model, matrix, y, orders, rows, blocked_good):
    p, a = model.predict_proba(matrix[rows])[:, 1], orders.amount.to_numpy()[rows]
    return float(min(GRID, key=lambda t: cost(p >= t, y[rows], a, blocked_good)))


def evaluate(model, matrix, y, orders, rows, t, blocked_good):
    p, a = model.predict_proba(matrix[rows])[:, 1], orders.amount.to_numpy()[rows]
    return {"auc": round(roc_auc_score(y[rows], p), 3),
            "cost": round(1000 * cost(p >= t, y[rows], a, blocked_good) / rows.sum())}


def register(model, t, report):
    text = model.booster_.model_to_string().encode()
    return {"weights": hashlib.sha256(text).hexdigest()[:12], "threshold": t, **report}


def pipeline(kinds=(1, 4), trees=100, blocked_good=25, seed=0):
    """The order-risk model's pipeline, as steps with declared inputs and outputs."""
    rows = ("train_rows", "val_rows", "test_rows")
    return [
        Step("world", world, (), ("orders", "log"), {"seed": seed}),
        Step("features", build, ("orders", "log"), ("matrix",)),
        Step("labels", labels, ("orders",), ("y",), {"kinds": kinds}),
        Step("split", split, ("orders",), rows),
        Step("train", train, ("matrix", "y", "train_rows"), ("model",),
             {"trees": trees}),
        Step("threshold", threshold, ("model", "matrix", "y", "orders", "val_rows"),
             ("t",), {"blocked_good": blocked_good}),
        Step("evaluate", evaluate, ("model", "matrix", "y", "orders", "test_rows", "t"),
             ("report",), {"blocked_good": blocked_good}),
        Step("register", register, ("model", "t", "report"), ("version",)),
    ]


def order(steps):
    """The steps in an order where each runs after the steps that write its inputs."""
    maker = {out: s.name for s in steps for out in s.outputs}
    for s in steps:
        missing = [i for i in s.inputs if i not in maker]
        if missing:
            raise ValueError(f"{s.name} reads {missing}, which no step writes")
    graph = {s.name: {maker[i] for i in s.inputs} for s in steps}
    try:
        names = list(TopologicalSorter(graph).static_order())
    except CycleError as e:
        raise ValueError("cycle: " + " -> ".join(e.args[1])) from None
    by_name = {s.name: s for s in steps}
    return [by_name[n] for n in names]


def fingerprint(x):
    """A short hash of an artefact's content: equal content, equal fingerprint."""
    if isinstance(x, pd.DataFrame):
        data = pd.util.hash_pandas_object(x).to_numpy().tobytes()
        data += str(list(x)).encode()
    elif isinstance(x, np.ndarray):
        data = x.tobytes() + str(x.dtype).encode()
    elif isinstance(x, lgb.LGBMClassifier):
        data = x.booster_.model_to_string().encode()
    else:
        data = json.dumps(x, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()[:12]


def run(steps):
    """Run each step in order on the artefacts written before it, and keep them all."""
    store = {}
    for s in order(steps):
        out = s.fn(*(store[i] for i in s.inputs), **s.params)
        out = out if len(s.outputs) > 1 else (out,)
        store |= dict(zip(s.outputs, out, strict=True))
        print(f"{s.name:10s}",
              " ".join(f"{k}={fingerprint(store[k])}" for k in s.outputs))
    return store


art = run(pipeline())
print(art["version"])
