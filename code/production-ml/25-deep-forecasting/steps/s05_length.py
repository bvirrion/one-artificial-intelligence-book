"""Forecasting 1,500 item-store series at once (chapter 25)."""
import lightgbm as lgb
import numpy as np
from demand import ITEM, LAUNCH, ON_SALE, PARAMS, Y, features, grid, local_hw
from lab import forecasting

ORIGIN, H = 688, 14  # one origin; every series cut to its last L days before it
actual = Y[:, ORIGIN:ORIGIN + H]
scale = np.array([forecasting.seasonal_scale(Y[s, LAUNCH[ITEM[s]]:ORIGIN])
                  for s in range(len(Y))])
keep = scale > 0  # MASE on the full history's scale, so every length is scored alike
mase = lambda f: np.abs(actual - f).mean(axis=1)[keep] / scale[keep]  # noqa: E731


def global_gbm(days):
    """LightGBM on every series' last `days` days, scaled by their last 91 at most."""
    w = min(days, 91)
    on, recent = ON_SALE[:, ORIGIN - w:ORIGIN], Y[:, ORIGIN - w:ORIGIN]
    sc = (recent * on).sum(axis=1) / np.maximum(on.sum(axis=1), 1) + 0.1
    z = Y / sc[:, None]
    s, d = grid(np.arange(ORIGIN - days + 41, ORIGIN))  # the lags reach 41 days back
    s, d = s[ON_SALE[s, d]], d[ON_SALE[s, d]]
    model = lgb.LGBMRegressor(**PARAMS).fit(features(z, s, d, True), z[s, d],
                                            categorical_feature=[11, 12])
    s2, d2 = grid(np.arange(ORIGIN, ORIGIN + H))
    guess = model.predict(features(z, s2, d2, True)).reshape(len(Y), H)
    return np.maximum(guess, 0) * sc[:, None]


print(f"origin {ORIGIN}, {keep.sum()} series; MASE with only the last L days of each")
print("     L   seasonal naive   Holt-Winters, each   LightGBM, all   LightGBM - HW")
for days in (49, 56, 70, 91, 182, 364):
    x = Y[:, ORIGIN - days:ORIGIN]
    sn, hw, gb = (mase(f) for f in (forecasting.seasonal_naive(x, H), local_hw(x, H),
                                    global_gbm(days)))
    half = 1.96 * (gb - hw).std(ddof=1) / np.sqrt(len(gb))
    print(f"  {days:4d}   {sn.mean():14.3f}   {hw.mean():18.3f}   {gb.mean():13.3f}   "
          f"{(gb - hw).mean():+.3f} +- {half:.3f}")
