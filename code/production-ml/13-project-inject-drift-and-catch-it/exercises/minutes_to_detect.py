"""The weekend problem: the chosen set's thresholds traded for delay and false pages, and
what the fraud ring and the concept shift take before the set sees them."""
import faultkit as K
import numpy as np

HARMFUL = [f for f in K.FAULTS if K.BUDGET[f] is not None]
CAP = 30  # a fault not seen in 30 days counts as 30 in the mean delay
runs = {f: K.replay(*K.run(f)) for f in K.FAULTS}
vals = {f: K.detectors(r)[0] for f, r in runs.items()}
clean = [K.detectors(K.replay(*K.run(None, seed)))[0] for seed in range(1, 7)]
weeks = len(clean) * (K.LAST - K.FIRST + 1) / 7


def fire(v, theta, z):
    """The set: psi_used above theta, schema as in the chapter, bbse outside z sd."""
    ref = v.bbse.loc[150:209].dropna()
    f = (v.psi_used > theta) | (v.schema > 0.005) | K.band(v.bbse, ref, z)
    return f.loc[K.FIRST:K.LAST]


def score(theta, z):
    delay = {f: K.first(fire(vals[f], theta, z), K.START[f]) for f in K.FAULTS}
    late = [f for f in HARMFUL if delay[f] is None or delay[f] > K.BUDGET[f]]
    late += ["harmless paged"] if delay["harmless"] is not None else []
    mean = np.mean([CAP if delay[f] is None else min(delay[f], CAP) for f in HARMFUL])
    false = sum(K.pages(fire(c, theta, z)).sum() for c in clean) / weeks
    return delay, late, mean, false


print("Part I: the set's thresholds against its delay and its false pages")
print("psi_used  bbse band  false pages a week  mean delay  over budget")
rows = []
for theta in (0.1, 0.2, 0.4):
    for z in (2.0, 2.5, 2.75, 3.0, 3.5):
        delay, late, mean, false = score(theta, z)
        rows.append((false, mean, theta, z, delay))
        print(f"  {theta:6.1f}  {z:9.2f}  {false:18.2f}  {mean:10.2f}  "
              f"{', '.join(late) or '-'}")
print("Part II: the curve, the settings no other beats on both counts")
seen = set()
for false, mean, theta, z, _ in sorted(rows):
    if (round(false, 2), round(mean, 2)) in seen:
        continue  # the same point from another psi_used threshold
    seen.add((round(false, 2), round(mean, 2)))
    if not any(f2 <= false and m2 < mean or f2 < false and m2 <= mean
               for f2, m2, *_ in rows):
        print(f"  {false:5.2f} false pages a week, mean delay {mean:5.2f} days "
              f"(psi_used {theta}, bbse {z})")
s, h, _, p = runs["ring"]
st, days = K.START["ring"], K.FAULTS["ring"][3]
ring = (s.day >= st) & (s.day < st + days) & (s.kind == 2)
print(f"Part III: the ring placed {ring.sum()} orders in its {days} days; the model blocked "
      f"{np.mean(p[ring.to_numpy()] >= K.t):.0%} of them")
s, h, _, p = runs["concept"]
st = K.START["concept"]
y, d = h.is_fraud.to_numpy() == 1, s.day.to_numpy()
lost = np.bincount(d[y & (p < K.t)] - 150, weights=(s.amount + 15).to_numpy()[y & (p < K.t)],
                   minlength=180)
extra = lost[st - 150:] - lost[st - 150 - 28:st - 150].mean()  # above the four weeks before
print(f"  the concept shift: frauds passed ${lost[st - 178:st - 150].mean():,.0f} a day in "
      f"the four weeks before, ${lost[st - 150:st - 136].mean():,.0f} in its first two")
for z in (2.0, 2.5, 2.75, 3.0, 3.5):
    dz = score(0.2, z)[0]["concept"]
    upto = len(extra) if dz is None else dz
    print(f"  bbse band {z}: concept seen after {dz} days, ${extra[:upto].sum():,.0f} "
          f"passed above the usual before")
