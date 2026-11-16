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


def event_study(panel, base=START - 1):
    """For each week, opted-in minus other markets in log orders relative to the week
    before the start, with a 95 % half-width over markets."""
    wide = panel.pivot(index="market", columns="week", values="log_orders")
    rel = wide.sub(wide[base], axis=0)
    t = panel.groupby("market").treated.first()
    a, b = rel[t == 1], rel[t == 0]
    gap = a.mean() - b.mean()
    half = 1.96 * np.sqrt(a.var() / len(a) + b.var() / len(b))
    return gap, half


gap, half = event_study(panel)
for name, x in (("gap", gap), ("half-width", half)):
    print(f"event study, {name}:")
    for w in range(0, 52, 10):
        row = " ".join(f"{v:+.3f}" for v in x[w:w + 10])
        print(f"  weeks {w:2d}-{min(w + 9, 51):2d} {row}")
slope = np.polyfit(np.arange(START), gap[:START], 1)[0] * 52
print(f"before the start the gap grows {slope:+.3f} a year; growth comparison "
      f"{naive_change(markets):+.4f}; mean gap after {gap[START:].mean():+.4f}")
