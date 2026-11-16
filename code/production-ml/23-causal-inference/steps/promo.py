"""Chapter 23's estimators as functions of a promotion panel, gathered from the steps:
the growth comparison (s02), adjustment (s04), weighting (s05), the event study (s06)
and departures from each market's own trend (s07). Used by s08, s09 and the
exercises."""
import numpy as np
import pandas as pd
from lab import shopworld
from sklearn.linear_model import LogisticRegression

START = 30


def load(**knobs):
    panel = shopworld.promotion_panel(**knobs)
    panel["log_orders"] = np.log(panel["orders"])
    return panel


def prepare(panel):
    """One row per market: treated, size, past growth, the change in mean log orders
    from before the start to after, and the departure from its own trend."""
    m = panel.groupby("market").agg(treated=("treated", "first"),
                                    size=("size", "first"),
                                    past_growth=("past_growth", "first"))
    before = panel[panel.post == 0].groupby("market").log_orders.mean()
    after = panel[panel.post == 1].groupby("market").log_orders.mean()
    m["after"], m["change"] = after, after - before
    out = {}
    for k, g in panel.groupby("market"):
        pre, post = g[g.post == 0], g[g.post == 1]
        line = np.polyfit(pre.week, pre.log_orders, 1)
        out[k] = (post.log_orders - np.polyval(line, post.week)).mean()
    m["departure"] = pd.Series(out)
    return m


def naive_change(m):
    return m[m.treated == 1].change.mean() - m[m.treated == 0].change.mean()


def adjusted(m, cols=("size", "past_growth")):
    parts = [np.ones(len(m)), m.treated]
    parts += [np.log(m["size"]) if c == "size" else m[c] for c in cols]
    X = np.column_stack(parts)
    return np.linalg.lstsq(X, m.change.to_numpy(), rcond=None)[0][1]


def propensity(m, C=100.0):
    x = ((m.past_growth - m.past_growth.mean()) / m.past_growth.std()).to_frame()
    return LogisticRegression(C=C).fit(x, m.treated).predict_proba(x)[:, 1]


def weighted(m, C=100.0):
    e, t = propensity(m, C), m.treated.to_numpy()
    w1, w0 = t / e, (1 - t) / (1 - e)
    return (w1 @ m.change / w1.sum()) - (w0 @ m.change / w0.sum())


def trend_change(m):
    return m[m.treated == 1].departure.mean() - m[m.treated == 0].departure.mean()


ESTIMATORS = {"growth": naive_change, "adjusted": adjusted, "weighted": weighted,
              "own trends": trend_change}


def bootstrap(m, estimate, reps=2_000, seed=0):
    rng = np.random.default_rng(seed)
    draws = [estimate(m.iloc[rng.integers(0, len(m), len(m))]) for _ in range(reps)]
    return estimate(m), *np.percentile(draws, [2.5, 97.5])


def event_study(panel, base=START - 1):
    wide = panel.pivot(index="market", columns="week", values="log_orders")
    rel = wide.sub(wide[base], axis=0)
    t = panel.groupby("market").treated.first()
    a, b = rel[t == 1], rel[t == 0]
    return a.mean() - b.mean(), 1.96 * np.sqrt(a.var() / len(a) + b.var() / len(b))
