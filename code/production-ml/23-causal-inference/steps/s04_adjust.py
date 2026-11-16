"""A promotion no one randomised: 40 markets of the generated shop (chapter 23)."""
import numpy as np
from lab import shopworld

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


for name, f in (("after the start", naive_after), ("growth", naive_change),
                ("adjusted", adjusted)):
    est, low, high = bootstrap(markets, f)
    print(f"{name:15s}: {est:+.4f} [{low:+.4f}, {high:+.4f}] in log orders; "
          f"truth {panel.attrs['true_effect']:+.4f}")
