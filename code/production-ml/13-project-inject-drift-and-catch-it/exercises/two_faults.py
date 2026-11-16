"""The covariate shift and the harmless change on the same day: which inputs moved."""
import faultkit as K
import pandas as pd
from lab.driftdetect import psi
from lab.shopworld import make_world

start = 260
w = make_world(seed=0, days=K.DAYS, knobs={"drift": 0, "covariate": (start, 1.0),
                                           "harmless": (start, 1.0)})
s, h, Xs, score = K.replay(w.orders, w.orders)
v = K.drift(s, score)
print(f"day {start + 1}: psi_used {v.psi_used[start + 1]:.3f}, "
      f"psi_inputs {v.psi_inputs[start + 1]:.3f}, psi_score {v.psi_score[start + 1]:.3f}")
ref, now = s.day.between(150, 209), s.day == start + 1
gain = dict(zip(K.X.columns, K.model.booster_.feature_importance("gain"), strict=True))
total = sum(gain.values())
rows = [(c, psi(s.loc[ref, c].astype(str) if c in K.CAT else s.loc[ref, c],
                s.loc[now, c].astype(str) if c in K.CAT else s.loc[now, c]),
         gain[c] / total) for c in K.NUM + K.CAT]
print(pd.DataFrame(rows, columns=["input", "psi", "gain share"]).sort_values(
    "psi", ascending=False).round(4).to_string(index=False))
