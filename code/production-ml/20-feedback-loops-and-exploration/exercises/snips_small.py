"""Exercise 5: IPS and SNIPS on small logs of 500 impressions."""
import numpy as np
from loopkit import upto

s11 = upto("s11_snips", "rows = []")
s11.N = 500
ips, snips, truth = [], [], []
for seed in range(400):
    users, shown, propensity, click = s11.log(1_000 + seed)
    target = s11.scores(s11.X2, s11.Y2, users).argmax(axis=1)
    w = (target == shown) / propensity
    ips.append(np.mean(w * click))
    snips.append(np.sum(w * click) / np.sum(w) if w.sum() else np.nan)
    truth.append(s11.world.show(users, target[:, None], day=s11.START,
                                seed=5_000 + seed)["click"].mean())
ips, snips, truth = map(np.array, (ips, snips, truth))
print(f"400 logs of 500: truth {truth.mean():.4f}")
print(f"  IPS   mean {ips.mean():.4f}  sd {ips.std():.4f}  "
      f"median {np.median(ips):.4f}  below the truth {np.mean(ips < truth):.3f}")
print(f"  SNIPS mean {np.nanmean(snips):.4f}  sd {np.nanstd(snips):.4f}  "
      f"median {np.nanmedian(snips):.4f}  below the truth {np.mean(snips < truth):.3f}")
