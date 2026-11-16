"""Sponsored listings on the generated shop: predicting clicks (chapter 19)."""
import zlib
from collections import Counter

import numpy as np
from adshop import advertisers, impressions
from lab.recsim import CATEGORIES

ads = advertisers()  # thirty advertisers, three per category of lab.recsim's shop
train = impressions(400_000, seed=1)  # four days of sponsored impressions
test = impressions(100_000, seed=2)  # held-out impressions of the same days


def features(df):
    """Each impression's sparse features, as strings: one per field, and two crossed."""
    a, q = df.adv.astype(str), df["query"]
    same = np.array(CATEGORIES)[ads.category[df.adv]] == q.to_numpy()
    cols = ["adv=" + a, "query=" + q, "adv_query=" + a + "_" + q,
            "same_category=" + np.where(same, "yes", "no"),
            "listing=" + df.listing.astype(str), "pos=" + df.pos.astype(str),
            "device=" + df.device, "hour=" + df.hour.astype(str)]
    return np.stack([np.asarray(c, dtype=object) for c in cols], axis=1)


def hashed(feats, bits):
    """Each feature's bucket among 2**bits: the crc32 of its name, modulo."""
    bucket = {f: zlib.crc32(f.encode()) % 2**bits for f in set(feats.ravel())}
    return np.vectorize(bucket.get)(feats)


f_train, f_test = features(train), features(test)
names = sorted(set(f_train.ravel()))
print(f_train[0])
print(f"{len(names):,} distinct features: " + ", ".join(
    f"{k} {v:,}" for k, v in Counter(n.split("=")[0] for n in names).items()))
for bits in (6, 8, 12, 18):
    b = hashed(np.array(names, dtype=object), bits)
    load = Counter(b)
    print(f"2^{bits:<2d} buckets: {len(load):6,d} used, "
          f"{sum(c for c in load.values() if c > 1):5,d} features share a bucket")
