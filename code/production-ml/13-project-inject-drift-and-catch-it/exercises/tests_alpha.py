"""The per-input tests at three levels: the share of clean days they fire on (four clean
shops), and their delay on four faults of the campaign."""
import faultkit as K

clean = [K.drift(*K.replay(*K.run(None, seed))[::3]) for seed in range(4)]
faults = {f: K.drift(*K.replay(*K.run(f))[::3]) for f in ("covariate", "concept", "cents",
                                                           "harmless")}
print("level     clean days firing  covariate  concept  cents  harmless")
for alpha in (0.01, 0.001, 0.0001):
    share = sum((c.tests.loc[K.FIRST:] < alpha).mean() for c in clean) / len(clean)
    d = [K.first((v.tests < alpha).loc[K.FIRST:], K.START[f]) for f, v in faults.items()]
    cells = [f"{'-' if x is None else x:>{w}}" for x, w in zip(d, (9, 9, 7, 10), strict=True)]
    print(f"  {alpha:<8g} {share:17.1%} " + "".join(cells))
