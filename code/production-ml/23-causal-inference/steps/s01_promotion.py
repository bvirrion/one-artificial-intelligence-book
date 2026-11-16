"""A promotion no one randomised: 40 markets of the generated shop (chapter 23)."""
import numpy as np
from lab import shopworld

panel = shopworld.promotion_panel(seed=0)  # weekly orders, 52 weeks, seeded
START = 30  # free delivery from week 30 in the markets that opted in
panel["log_orders"] = np.log(panel["orders"])
markets = panel.groupby("market").agg(treated=("treated", "first"),
                                      size=("size", "first"),
                                      past_growth=("past_growth", "first"))
print(f"{len(markets)} markets, {markets.treated.sum()} opted in; weeks 0-51, "
      f"promotion from week {START}")
for t, name in ((1, "opted in"), (0, "the others")):
    m = markets[markets.treated == t]
    weekly = panel[panel.treated == t].groupby("post").orders.mean()
    print(f"  {name:10s} size {m['size'].median():6,.0f}, past growth "
          f"{m.past_growth.mean():+.3f} a year;\n    orders a market-week "
          f"{weekly[0]:6,.0f} before, {weekly[1]:6,.0f} after: "
          f"{weekly[1] / weekly[0] - 1:+.3f}")
