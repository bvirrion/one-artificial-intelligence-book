"""Forecasting 1,500 item-store series at once (chapter 25)."""
import numpy as np
from demand import LAUNCH, ON_SALE, PROMO, TIER, VOLUME, Y

print(f"{len(Y)} series (20 stores x 75 items) over {Y.shape[1]} days, generated")
q = np.quantile(VOLUME, [0.1, 0.5, 0.9])
print(f"mean units a day, days 365-645: 10 % of series under {q[0]:.2f}, median "
      f"{q[1]:.2f}, 90 % under {q[2]:.1f}, largest {VOLUME.max():.1f}")
for k, name in enumerate(("under 1 unit a day", "1 to 10", "over 10")):
    rows = TIER == k
    zero = (Y[rows] == 0)[ON_SALE[rows]].mean()
    share = Y[rows].sum() / Y.sum()
    print(f"  {name:18s} {rows.sum():4d} series, {share:.3f} of units, "
          f"{zero:.2f} of their days on sale sell nothing")
late = np.flatnonzero(LAUNCH)
print(f"items launched late: {', '.join(f'{i} on day {LAUNCH[i]}' for i in late)}")
on = PROMO[np.tile(np.arange(75), 20)] == 1
print(f"planned promotions: {PROMO.mean():.3f} of item-days; a series-day on promotion "
      f"sells {Y[on & ON_SALE].mean() / Y[~on & ON_SALE].mean():.2f} times the others")
