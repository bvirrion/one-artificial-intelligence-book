"""Sponsored listings on the generated shop: predicting clicks (chapter 19)."""
import zlib
from collections import Counter

import numpy as np
import scipy.sparse as sp
from adshop import advertisers, impressions
from lab.recsim import CATEGORIES
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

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


def design(b, bits):
    """A sparse 0/1 matrix with one column per bucket, from each row's buckets."""
    n, k = b.shape
    return sp.csr_matrix((np.ones(n * k), b.ravel(), np.arange(0, n * k + 1, k)),
                         shape=(n, 2**bits))


f_train, f_test = features(train), features(test)
count = Counter(f_train.ravel())  # how often each feature occurs in training
print(f"always predicting the mean: log loss "
      f"{log_loss(test.click, np.full(len(test), train.click.mean())):.4f}")
for bits in (18, 8):
    model = LogisticRegression(C=1.0, max_iter=500)
    model.fit(design(hashed(f_train, bits), bits), train.click)
    p = model.predict_proba(design(hashed(f_test, bits), bits))[:, 1]
    by_adv = test.assign(pred=p).groupby("adv")[["pred", "p"]].sum()
    ratio = by_adv.pred / by_adv.p  # predicted clicks over the simulator's expected
    print(f"2^{bits}: log loss {log_loss(test.click, p):.4f}, "
          f"AUC {roc_auc_score(test.click, p):.4f}, predicted over true clicks by "
          f"advertiser from {ratio.min():.3f} to {ratio.max():.3f}")
worst = ratio.sub(1).abs().idxmax()
print(f"worst at 2^8: adv={worst}, {(train.adv == worst).mean():.2%} of impressions, "
      f"predicted at {ratio[worst]:.2f} times its true clicks")
bucket = {f: zlib.crc32(f.encode()) % 2**8 for f in count}
for f in sorted(count):
    if f.startswith((f"adv={worst}", f"adv_query={worst}_")) and count[f] > 1_000:
        same = [o for o in count if bucket[o] == bucket[f] and o != f]
        rival = max(same, key=count.get)
        print(f"  {f} ({count[f]:,} times) shares its bucket with {rival} "
              f"({count[rival]:,} times)")
