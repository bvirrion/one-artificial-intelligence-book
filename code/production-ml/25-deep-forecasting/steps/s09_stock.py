"""Forecasting 1,500 item-store series at once (chapter 25)."""
import numpy as np
from demand import ACTUAL, forecasts

SHORT, LEFT = 3.0, 1.0  # dollars: margin lost per unit short, cost per unit thrown away


def stock(order):
    """Each series-day stocked with `order` units (rounded), against the demand."""
    order = np.round(order)
    short = np.maximum(ACTUAL - order, 0)
    left = np.maximum(order - ACTUAL, 0)
    out_days = np.mean(short > 0)
    cost = SHORT * short.mean() + LEFT * left.mean()
    return (f"{out_days:.3f}   {short.sum() / ACTUAL.sum():.3f}   "
            f"{left.sum() / ACTUAL.sum():.3f}   {cost:.3f}")


print(f"a unit short loses ${SHORT:.0f}, a unit left over costs ${LEFT:.0f}; "
      "every series-day of the 5 origins")
print(f"  {'stock to':24s} days short, units short, units left (both / demand), "
      "$ a series-day")
for name, kw in (("the 0.5 quantile", {"objective": "quantile", "alpha": 0.5}),
                 ("the squared-error model", {}),
                 ("the 0.9 quantile", {"objective": "quantile", "alpha": 0.9})):
    print(f"  {name:24s} {stock(forecasts('gbm', ids=True, **kw)[0])}")
print("expected cost by quantile stocked, $ a series-day")
for a in (0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95):
    order = forecasts("gbm", ids=True, objective="quantile", alpha=a)[0]
    print(f"  {a:.2f}  {stock(order).split()[-1]}")
