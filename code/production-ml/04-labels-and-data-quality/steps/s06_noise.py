import numpy as np
from lab.shopworld import make_world

w = make_world(seed=0)
o = w.orders
truth = o.is_fraud.to_numpy()
label = w.labels_known_at(300).to_numpy()  # chargebacks known on day 300
train = (o.day < 240).to_numpy()  # every training label has matured
week = (o.day.between(150, 156) & (o.category == "digital")).to_numpy()
flip = np.random.default_rng(0).random(len(o)) < 0.01  # 1 % of labels flipped at random
noisy = label.copy()
noisy[week] = 1  # a review team marked a week of digital orders as fraud
noisy[flip] = 1 - noisy[flip]
kind = np.select([flip, week & (label == 0), label != truth],
                 ["random flip", "review team", "chargeback error"], "correct")
print(f"training labels marked fraud: {noisy[train].sum():,} "
      f"(chargebacks alone {label[train].sum():,})")
for k in ("chargeback error", "review team", "random flip"):
    print(f"{k:16s}: {(kind[train] == k).sum():5,} wrong labels")
