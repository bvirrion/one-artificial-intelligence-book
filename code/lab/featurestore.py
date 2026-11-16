"""A small feature store for Book 15: window counts over an event log, read as of a time offline and as of now online.

A feature view counts (or sums) an entity's events of one kind in a trailing window, for instance "orders on this
card in the last 24 hours". The store keeps the event log it was given, sorted, and answers two questions:

    get_historical(frame, ...)   for each row (entity, ts): the value from events strictly before ts (point in time),
                                 or up to and including ts when include_current=True (the leak a careless join makes)
    get_online(entity, now)      the value a request at `now` would read: only events already materialised by the
                                 last refresh (every `refresh_s` seconds), and NaN when the store's data is older
                                 than `ttl_s` at `now` (a value too old to trust is missing, not stale)

So the offline and online answers agree exactly when refresh_s = 0 and the request comes after its own event; every
gap between them is one a chapter can measure. The offline store is written to `root` as one CSV per view version
(entity, ts, value after each event), the form a batch job would produce; reads use the in-memory log.

    from lab.featurestore import FeatureView, FeatureStore
    fs = FeatureStore(".lab-cache/fs", refresh_s=600)
    fs.register(FeatureView("card_orders_24h", "card_id", 86_400))
    fs.ingest(events)                               # lab.shopworld.events(world)
    X = fs.get_historical(orders, ["card_orders_24h"])

Book 15, ch. 2 onwards; frozen when chapter 2's outputs were captured (sources/production-ml/LAB_INTERFACE.md).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["FeatureView", "FeatureStore"]

_SHIFT, _OFFSET = np.int64(2 ** 36), np.int64(10 ** 6)   # ts < 2**36 s; entity ids above -10**6


def _key(entity, ts):
    """One sortable int64 per (entity, ts): events of an entity are contiguous and in time order."""
    return (np.asarray(entity, np.int64) + _OFFSET) * _SHIFT + np.asarray(ts, np.int64)


@dataclass(frozen=True)
class FeatureView:
    """A trailing-window aggregate of one kind of event per entity. agg is 'count' or 'sum' (of `column`)."""
    name: str
    entity: str
    window_s: int
    kind: str = "order"
    agg: str = "count"
    column: str | None = None
    version: int = 1
    owner: str = "risk"
    description: str = ""


class FeatureStore:
    def __init__(self, root, refresh_s: int = 0, ttl_s: int | None = None):
        self.root = Path(root)
        self.refresh_s, self.ttl_s = refresh_s, ttl_s
        self.views: dict[str, FeatureView] = {}
        self._index: dict[str, tuple] = {}
        self.events = None
        self.watermark = None

    def register(self, view: FeatureView) -> None:
        if view.name in self.views and self.views[view.name] != view:
            old = self.views[view.name]
            if view.version <= old.version:
                raise ValueError(f"{view.name}: a changed definition needs a new version (have v{old.version})")
        self.views[view.name] = view
        if self.events is not None:
            self._build(view)

    def catalogue(self) -> pd.DataFrame:
        rows = [dict(name=v.name, version=v.version, entity=v.entity, kind=v.kind, agg=v.agg,
                     window_h=v.window_s / 3600, owner=v.owner, description=v.description)
                for v in self.views.values()]
        return pd.DataFrame(rows)

    def ingest(self, events: pd.DataFrame) -> None:
        """Keep the event log (ts, kind, entity columns, and any summed column), sorted by time."""
        self.events = events.sort_values("ts", kind="stable").reset_index(drop=True)
        self.watermark = int(self.events.ts.max())   # the store knows nothing after its latest event
        for v in self.views.values():
            self._build(v)

    def _build(self, v: FeatureView) -> None:
        ev = self.events if v.kind == "any" else self.events[self.events.kind == v.kind]
        ent = ev[v.entity].to_numpy(np.int64)
        ts = ev.ts.to_numpy(np.int64)
        val = np.ones(len(ev)) if v.agg == "count" else ev[v.column].to_numpy(float)
        key = _key(ent, ts)
        order = np.argsort(key, kind="stable")
        cum = np.concatenate([[0.0], np.cumsum(val[order])])
        self._index[v.name] = (key[order], ent[order], ts[order], cum)

    def _window(self, name, entity, t_hi, t_lo, right):
        """Aggregate of events with t_lo <= ts < t_hi (ts <= t_hi when right), per query."""
        key, _, _, cum = self._index[name]
        e = np.asarray(entity, np.int64)
        j_hi = np.searchsorted(key, _key(e, np.asarray(t_hi, np.int64)), side="right" if right else "left")
        j_lo = np.searchsorted(key, _key(e, np.asarray(t_lo, np.int64)), side="left")
        return cum[j_hi] - cum[j_lo]

    def get_historical(self, frame: pd.DataFrame, names, ts_col: str = "ts",
                       include_current: bool = False) -> pd.DataFrame:
        """Point-in-time values for each row of `frame`: one column per view, from events strictly before the row's
        ts (or up to and including it when include_current, which counts the row's own event)."""
        out = pd.DataFrame(index=frame.index)
        t = frame[ts_col].to_numpy(np.int64)
        for name in names:
            v = self.views[name]
            out[name] = self._window(name, frame[v.entity].to_numpy(np.int64), t, t - v.window_s, include_current)
        return out

    def get_online(self, entity: int, name: str, now: int) -> float:
        """The value a request at `now` reads: events materialised by the last refresh before `now`, within the
        window; NaN if the store's data (the last refresh, or its latest event if older) is older than ttl_s."""
        v = self.views[name]
        visible = now if self.refresh_s == 0 else (now // self.refresh_s) * self.refresh_s
        if self.ttl_s is not None and now - min(visible, self.watermark) > self.ttl_s:
            return float("nan")
        value = self._window(name, [entity], np.array([visible]), np.array([now - v.window_s]), False)[0]
        return float(value)

    def materialise(self, name: str) -> Path:
        """Write the offline table of a view (entity, ts, value just after each event) as a batch job would."""
        v = self.views[name]
        _, ent, ts, _ = self._index[name]
        after = self._window(name, ent, ts, ts - v.window_s, True)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{v.name}_v{v.version}.csv"
        pd.DataFrame({v.entity: ent, "ts": ts, v.name: after}).to_csv(path, index=False)
        return path
