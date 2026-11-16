"""A promotion no one randomised: 40 markets of the generated shop (chapter 23)."""
import numpy as np
import pandas as pd
from lab import shopworld
from sklearn.linear_model import LogisticRegression

panel = shopworld.promotion_panel(seed=0)  # weekly orders, 52 weeks, seeded
START = 30  # free delivery from week 30 in the markets that opted in
panel["log_orders"] = np.log(panel["orders"])
markets = panel.groupby("market").agg(treated=("treated", "first"),
                                      size=("size", "first"),
                                      past_growth=("past_growth", "first"))
before = panel[panel.post == 0].groupby("market").log_orders.mean()
after = panel[panel.post == 1].groupby("market").log_orders.mean()
markets["after"], markets["change"] = after, after - before  # in log orders


def naive_after(m):
    """Opted-in markets minus the others, after the start."""
    return m[m.treated == 1].after.mean() - m[m.treated == 0].after.mean()


def naive_change(m):
    """Their growth minus the others' growth: a before-and-after comparison."""
    return m[m.treated == 1].change.mean() - m[m.treated == 0].change.mean()


def bootstrap(m, estimate, reps=2_000, seed=0):
    """The estimate with a 95 % interval from resampling markets."""
    rng = np.random.default_rng(seed)
    draws = [estimate(m.iloc[rng.integers(0, len(m), len(m))]) for _ in range(reps)]
    return estimate(m), *np.percentile(draws, [2.5, 97.5])


def adjusted(m):
    """The treated coefficient of a regression of the change on the market's size and
    past growth: the comparison made among markets alike in both."""
    X = np.column_stack([np.ones(len(m)), m.treated, np.log(m["size"]), m.past_growth])
    return np.linalg.lstsq(X, m.change.to_numpy(), rcond=None)[0][1]


def propensity(m):
    """Each market's chance of opting in, given its past growth: a logistic
    regression, with a light penalty so no market gets a chance of exactly 0 or 1."""
    x = ((m.past_growth - m.past_growth.mean()) / m.past_growth.std()).to_frame()
    model = LogisticRegression(C=100.0).fit(x, m.treated)
    return model.predict_proba(x)[:, 1]


def weighted(m):
    """Inverse propensity weighting: each market counts 1/e if it opted in and
    1/(1 - e) if not, so both groups stand for all 40 markets."""
    e, t = propensity(m), m.treated.to_numpy()
    w1, w0 = t / e, (1 - t) / (1 - e)
    return (w1 @ m.change / w1.sum()) - (w0 @ m.change / w0.sum())


def detrended(panel):
    """Each market's post-start log orders minus its own pre-start straight line."""
    out = {}
    for k, g in panel.groupby("market"):
        pre, post = g[g.post == 0], g[g.post == 1]
        line = np.polyfit(pre.week, pre.log_orders, 1)
        out[k] = (post.log_orders - np.polyval(line, post.week)).mean()
    return pd.Series(out)


def trend_change(m):
    """Difference in differences of departures from each market's own trend."""
    return m[m.treated == 1].departure.mean() - m[m.treated == 0].departure.mean()


markets["departure"] = detrended(panel)
e, t = propensity(markets), markets.treated.to_numpy()
for g, w in ((1, 1 / e), (0, 1 / (1 - e))):
    w = w[t == g]
    print(f"{'opted in' if g else 'others':8s}: propensity {e[t == g].min():.3f} to "
          f"{e[t == g].max():.3f}; {len(w)} markets weigh like "
          f"{w.sum()**2 / (w @ w):.1f}")
for name, f in (("growth", naive_change), ("adjusted", adjusted),
                ("weighted", weighted), ("own trends", trend_change)):
    est, low, high = bootstrap(markets, f)
    print(f"{name:15s}: {est:+.4f} [{low:+.4f}, {high:+.4f}] in log orders; "
          f"truth {panel.attrs['true_effect']:+.4f}")
