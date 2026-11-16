"""Exercise 6: BBSE's estimate of the fraud rate from windows of 1 to 30 days, under the threefold wave."""
import numpy as np
import shift as S
from lab.driftdetect import bbse, confusion

C = confusion(S.p_ref >= S.threshold, S.y[S.ref])
w = S.world(S.SCENARIOS["label"]).orders
days, fraud = w.day.to_numpy(), w.is_fraud.to_numpy()
block = S.scores(S.features(w)) >= S.threshold
print(f"true fraud rate, days 240-299: {fraud[(days >= 240) & (days < 300)].mean():.4f}")
print("window (days)  windows  mean estimate  spread (sd)  smallest  largest")
for length in (1, 3, 7, 15, 30, 60):
    est = []
    for start in range(240, 300 - length + 1, length):
        rows = (days >= start) & (days < start + length)
        est.append(bbse(C, block[rows])["prior_cur"][1])
    est = np.array(est)
    print(f"{length:13d}  {len(est):7d}  {est.mean():13.4f}  {est.std(ddof=1) if len(est) > 1 else 0:11.4f}"
          f"  {est.min():8.4f}  {est.max():7.4f}")
