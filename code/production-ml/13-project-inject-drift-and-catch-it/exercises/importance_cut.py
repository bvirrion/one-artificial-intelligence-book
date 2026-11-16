"""The inputs psi_used watches, for four cuts of the model's gain, and what it sees."""
import faultkit as K
import numpy as np

gain = K.model.booster_.feature_importance("gain")
share = dict(zip(K.X.columns, gain / gain.sum(), strict=True))
faults = ("covariate", "harmless", "bot_burst", "renamed_category")
runs = {f: K.replay(*K.run(f)) for f in faults}
clean = [K.replay(*K.run(None, seed)) for seed in range(3)]
print("cut    watched                                  " + " ".join(f"{f[:9]:>9s}"
                                                               for f in faults) + "  clean")
for cut in (0.005, 0.01, 0.02, 0.05):
    K.USED = {c for c, g in share.items() if g >= cut}
    d = [K.first((K.drift(r[0], r[3]).psi_used > 0.2).loc[K.FIRST:], K.START[f])
         for f, r in runs.items()]
    false = np.mean([(K.drift(c[0], c[3]).psi_used > 0.2).loc[K.FIRST:].mean()
                     for c in clean])
    names = ",".join(sorted(c[:4] for c in K.USED & set(K.NUM + K.CAT)))
    print(f"{cut:5.1%}  {names:40s} " + " ".join(f"{'-' if x is None else x:>9}"
                                                 for x in d) + f"  {false:.1%}")
