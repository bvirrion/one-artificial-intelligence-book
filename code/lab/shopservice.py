"""The order-risk prediction service of Book 15.

Written in ch. 6, attacked in ch. 13, extended in ch. 28.
    Registry        model versions in a directory; aliases with an append-only history
    hour_local      the shop's hour of an order: the one definition both paths call
    batch_features  the training path: checkout columns, the hour, point-in-time views
    ScoringService  the serving path: one order, a model by alias, online views, a log
    serve, post     run a service on a local port in a thread; call it with a timeout

The service speaks JSON over HTTP with the standard library (http.server), which its
documentation says is not for production; it is here so that every part of the path
can be read. `fault` plants one bug of chapters 2-3 inside the service, for the
mutation tests of ch. 6:
    utc_hour        the hour is read from a clock set to UTC (ch. 3's server clock)
    leaky_window    the online read counts the order being scored (ch. 2's window)
"""
import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from lab.shopworld import CATEGORIES, DEVICES, OFFSET_HOURS, REGIONS

CHECKOUT = ["amount", "n_items", "account_age_days", "card_age_days", "new_device",
            "ship_bill_mismatch", "coupon", "device", "category", "region"]
CATEGORICAL = {"device": DEVICES, "category": CATEGORIES, "region": REGIONS}
FAULTS = ("utc_hour", "leaky_window")


class Registry:
    """Versions of named models in <root>/<name>/v<N>/, written once; aliases keep
    their history."""

    def __init__(self, root):
        self.root = Path(root)

    def register(self, name, model, manifest) -> int:
        """Store a new version and return its number; known weights keep theirs."""
        for n, old in self.versions(name).items():
            if old["weights"] == manifest["weights"]:
                return n
        n = len(self.versions(name)) + 1
        d = self.root / name / f"v{n}"
        d.mkdir(parents=True)
        booster = model.booster_ if hasattr(model, "booster_") else model
        booster.save_model(d / "model.txt")
        (d / "manifest.json").write_text(json.dumps(manifest, indent=1))
        return n

    def versions(self, name) -> dict:
        found = sorted((self.root / name).glob("v*"), key=lambda d: int(d.name[1:]))
        return {int(d.name[1:]): json.loads((d / "manifest.json").read_text())
                for d in found}

    def load(self, name, version):
        d = self.root / name / f"v{version}"
        manifest = json.loads((d / "manifest.json").read_text())
        return lgb.Booster(model_file=d / "model.txt"), manifest

    def _history(self, name) -> list:
        path = self.root / name / "aliases.json"
        return json.loads(path.read_text()) if path.exists() else []

    def set_alias(self, name, alias, version, reason="") -> None:
        """Point an alias at a version; every move is appended, none is erased."""
        move = {"alias": alias, "version": version, "reason": reason}
        history = self._history(name) + [move]
        (self.root / name / "aliases.json").write_text(json.dumps(history, indent=1))

    def resolve(self, name, alias) -> int:
        moves = [m for m in self._history(name) if m["alias"] == alias]
        if not moves:
            raise KeyError(f"{name}: no alias {alias!r}")
        return moves[-1]["version"]

    def promote(self, name, version, store, alias="production", reason="") -> None:
        """Move the alias only if the store serves every feature version the model
        was trained on."""
        _, m = self.load(name, version)
        wrong = {f: (v, store.views[f].version) for f, v in m["features"].items()
                 if f not in store.views or store.views[f].version != v}
        if wrong:
            raise ValueError(f"v{version} not promoted: (trained, served) {wrong}")
        self.set_alias(name, alias, version, reason)


def hour_local(ts):
    """The shop's hour of the day (UTC minus five hours), from Unix timestamps."""
    return (np.asarray(ts, dtype=np.int64) // 3600 + OFFSET_HOURS) % 24


def _frame(columns: dict, index=None) -> pd.DataFrame:
    df = pd.DataFrame(columns, index=index)
    for c, values in CATEGORICAL.items():
        df[c] = pd.Categorical(df[c], categories=list(values))
    return df


def batch_features(orders: pd.DataFrame, store, views) -> pd.DataFrame:
    """The training path: one row per order, the checkout columns, the shop's hour,
    and point-in-time views."""
    cols = {c: orders[c].to_numpy() for c in CHECKOUT}
    cols["hour_local"] = hour_local(orders.ts.to_numpy())
    X = _frame(cols, index=orders.index)
    return pd.concat([X, store.get_historical(orders, list(views))], axis=1)


class ScoringService:
    """Score one order at a time with the model an alias points at, reading views
    from an online store."""

    def __init__(self, registry, name, store, alias="production", log_path=None,
                 schema=None, fault=None):
        if fault is not None and fault not in FAULTS:
            raise ValueError(f"unknown fault {fault!r}; known: {', '.join(FAULTS)}")
        self.version = registry.resolve(name, alias)
        self.booster, self.manifest = registry.load(name, self.version)
        self.store, self.schema, self.fault = store, schema or {}, fault
        self.views = list(self.manifest["features"])
        self.log_path = Path(log_path) if log_path else None
        self._lock = threading.Lock()

    def features(self, order: dict) -> pd.DataFrame:
        cols = {c: [order[c]] for c in CHECKOUT}
        ts = int(order["ts"])
        if self.fault == "utc_hour":
            cols["hour_local"] = [datetime.fromtimestamp(ts, timezone.utc).hour]
        else:
            cols["hour_local"] = [int(hour_local(ts))]
        now = ts + 1 if self.fault == "leaky_window" else ts
        for v in self.views:
            entity = self.store.views[v].entity
            cols[v] = [self.store.get_online(int(order[entity]), v, now)]
        return _frame(cols)[self.manifest["columns"]]

    def check(self, order: dict) -> list:
        """The request's breaches of the schema: {column: (low, high)} or
        {column: allowed values}."""
        problems = []
        for c, rule in self.schema.items():
            value = order.get(c)
            if isinstance(rule, tuple):
                if value is None or not rule[0] <= value <= rule[1]:
                    problems.append(f"{c}={value} outside [{rule[0]:g}, {rule[1]:g}]")
            elif value not in rule:
                problems.append(f"{c}={value!r} not allowed")
        return problems

    def score(self, order: dict) -> dict:
        x = self.features(order)
        p = float(self.booster.predict(x)[0])
        out = {"order_id": order["order_id"], "score": p,
               "block": p >= self.manifest["threshold"], "version": self.version}
        if self.log_path is not None:
            values = {c: (v.item() if hasattr(v, "item") else v)
                      for c, v in x.iloc[0].items()}
            row = {"order_id": order["order_id"], "version": self.version, "score": p,
                   **values}
            with self._lock, self.log_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        return out

    def handler(self):
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # quiet: the feature log is the record
                pass

            def _reply(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/health":
                    self._reply(200, {"status": "ok", "version": service.version})
                else:
                    self._reply(404, {"error": "not found"})

            def do_POST(self):
                if self.path != "/score":
                    return self._reply(404, {"error": "not found"})
                order = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                problems = service.check(order)
                if problems:
                    return self._reply(422, {"error": "; ".join(problems)})
                self._reply(200, service.score(order))

        return Handler


def serve(service: ScoringService, port: int):
    """Run the service on 127.0.0.1:port in a daemon thread; returns the server
    (call .shutdown() to stop)."""
    server = ThreadingHTTPServer(("127.0.0.1", port), service.handler())
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def post(url: str, payload: dict, timeout: float | None = 2.0) -> tuple[int, dict]:
    """POST JSON and return (status, body); a 4xx or 5xx answer is returned, not
    raised."""
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def get(url: str, timeout: float = 2.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def payload(order) -> dict:
    """The JSON a checkout sends for one order: ids, timestamp and checkout columns,
    as plain Python values."""
    keys = ["order_id", "ts", "user_id", "card_id", "device_id"] + CHECKOUT
    return {k: (order[k].item() if hasattr(order[k], "item") else order[k])
            for k in keys}
