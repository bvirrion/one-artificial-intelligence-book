"""The model kept learning through day 5, FTRL-Proximal's online updates, against the
frozen one: adv 18's predicted over actual clicks in each quarter of the day."""
import numpy as np
import pandas as pd
from adkit import upto

S = upto("s05_calibration", 'print(f"held-out days')
d = S.day5
both = pd.concat([S.train, d.drop(columns="pred")], ignore_index=True)
_, loss = S.ftrl(S.hashed(S.features(both), 18), both.click.to_numpy(), l1=3.0)
online = np.where(both.click == 1, np.exp(-loss), 1 - np.exp(-loss))[len(S.train):]
quarter = np.arange(len(d)) * 4 // len(d)
print("quarter of day 5   adv 18 predicted over actual clicks: frozen   online")
for k in range(4):
    rows = (quarter == k) & (d.adv == 18).to_numpy()
    clicks = d.click.to_numpy()[rows].sum()
    print(f"{k + 1:16d} {d.pred.to_numpy()[rows].sum() / clicks:43.3f} "
          f"{online[rows].sum() / clicks:8.3f}")
