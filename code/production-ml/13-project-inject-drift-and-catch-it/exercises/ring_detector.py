"""A detector for the fraud ring: the most orders any one device placed in the trailing
three days, against the reference days' band; its delay and its clean days firing."""
import faultkit as K
import numpy as np
import pandas as pd


def busiest(s):
    """Per day, the largest number of orders one device placed in the trailing 3 days."""
    out = {}
    d, dev = s.day.to_numpy(), s.device_id.to_numpy()
    for k in K.DAYS_:
        m = (d > k - 3) & (d <= k)
        out[k] = np.bincount(pd.factorize(dev[m])[0]).max()
    return pd.Series(out)


def fires(v):
    return K.band(v, v.loc[150:209]).loc[K.FIRST:K.LAST] & (v.loc[K.FIRST:K.LAST]
                                                             > v.loc[150:209].mean())


ring = busiest(K.replay(*K.run("ring"))[0])
st = K.START["ring"]
print(f"ring from day {st}: busiest device {ring.loc[st - 3:st - 1].tolist()} before, "
      f"{ring.loc[st:st + 3].tolist()} from the start; reference mean "
      f"{ring.loc[150:209].mean():.1f}, sd {ring.loc[150:209].std():.1f}")
print(f"first firing: {K.first(fires(ring), st)} days after the start")
share = [fires(busiest(K.replay(*K.run(None, seed))[0])).mean() for seed in range(4)]
print(f"clean shops: {np.mean(share):.1%} of days firing ({', '.join(f'{x:.1%}' for x in share)})")
