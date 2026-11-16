"""Chapter 8's random audit as a detector: the fraud share of a sample of passed orders
over the trailing week, known two days later, against the reference band; with 5 % and
20 % of the passed orders audited."""
import faultkit as K
import numpy as np
import pandas as pd


def audit(s, h, score, share, seed=0):
    d, y = s.day.to_numpy(), h.is_fraud.to_numpy() == 1
    pick = (score < K.t) & (np.random.default_rng(seed).random(len(s)) < share)
    g = pd.DataFrame({"f": y[pick], "n": 1}).groupby(d[pick]).sum()
    week = g.reindex(K.DAYS_, fill_value=0).rolling(7).sum()
    return (week.f / week.n).shift(K.REVIEW_DAYS)


def fires(v):
    return K.band(v, v.loc[150:209].dropna()).loc[K.FIRST:K.LAST]


runs = {f: K.replay(*K.run(f)) for f in ("concept", "label", "harmless")}
clean = [K.replay(*K.run(None, seed)) for seed in range(4)]
for share in (0.05, 0.20):
    print(f"auditing {share:.0%} of passed orders, about {share * 740:.0f} a day")
    for f, (s, h, _, score) in runs.items():
        v, st = audit(s, h, score, share), K.START[f]
        d = K.first(fires(v), st)
        print(f"  {f:9s} fraud share {v.loc[st - 7:st - 1].mean():.2%} the week before, "
              f"{v.loc[st + 7:st + 13].mean():.2%} in its second; first firing "
              f"{'never' if d is None else f'{d} days'} after the start")
    false = np.mean([fires(audit(s, h, score, share)).mean() for s, h, _, score in clean])
    print(f"  clean shops: {false:.1%} of days firing")
