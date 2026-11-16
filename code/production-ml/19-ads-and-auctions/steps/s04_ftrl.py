"""Sponsored listings on the generated shop: predicting clicks (chapter 19)."""
import zlib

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


def weights(z, n, l1, alpha, beta, l2):
    """FTRL-Proximal's weights from its two sums: zero while |z| <= l1."""
    shrink = -(z - np.sign(z) * l1) / ((beta + np.sqrt(n)) / alpha + l2)
    return np.where(np.abs(z) <= l1, 0.0, shrink)


def ftrl(rows, y, l1, alpha=0.1, beta=1.0, l2=1.0, bits=18):
    """Per-coordinate FTRL-Proximal for logistic regression, one pass over the stream.
    Each row is predicted before the model learns from it: its log loss is the
    progressive validation of McMahan et al."""
    z, n, loss = np.zeros(2**bits), np.zeros(2**bits), np.empty(len(y))
    for t, (i, label) in enumerate(zip(rows, y, strict=True)):
        w = weights(z[i], n[i], l1, alpha, beta, l2)  # only this row's coordinates
        p = 1 / (1 + np.exp(-w.sum()))
        loss[t] = -np.log(p if label else 1 - p)
        g = p - label  # the gradient of the log loss, for every feature present
        sigma = (np.sqrt(n[i] + g * g) - np.sqrt(n[i])) / alpha
        z[i] += g - sigma * w
        n[i] += g * g
    return weights(z, n, l1, alpha, beta, l2), loss


f_train, f_test = features(train), features(test)
b_train, b_test = hashed(f_train, 18), hashed(f_test, 18)
batch = LogisticRegression(C=1.0, max_iter=500).fit(design(b_train, 18), train.click)
p = batch.predict_proba(design(b_test, 18))[:, 1]
print(f"batch logistic regression: {np.count_nonzero(batch.coef_):,} nonzero weights, "
      f"log loss {log_loss(test.click, p):.4f}, AUC {roc_auc_score(test.click, p):.4f}")
print("FTRL-Proximal  nonzero   progressive log loss after rows    test: log loss  AUC")
print(" " * 26 + "10,000   100,000   400,000")
for l1 in (0.0, 1.0, 3.0, 10.0):
    w, loss = ftrl(b_train, train.click.to_numpy(), l1)
    p = 1 / (1 + np.exp(-w[b_test].sum(axis=1)))
    print(f"l1 = {l1:4.1f}   {np.count_nonzero(w):9,d}   "
          + "    ".join(f"{loss[:k].mean():.4f}" for k in (10_000, 100_000, 400_000))
          + f"   {log_loss(test.click, p):11.4f}  {roc_auc_score(test.click, p):.4f}")
