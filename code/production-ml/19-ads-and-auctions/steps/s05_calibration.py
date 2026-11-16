"""Sponsored listings on the generated shop: predicting clicks (chapter 19)."""
import zlib

import numpy as np
from adshop import PLANTED, advertisers, impressions
from lab.recsim import CATEGORIES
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
w, _ = ftrl(b_train, train.click.to_numpy(), l1=3.0)  # the model the shop serves


def predict(df):
    return 1 / (1 + np.exp(-w[hashed(features(df), 18)].sum(axis=1)))


day5 = impressions(200_000, seed=4, drift=0.2)  # the next day, served by that model
day5["pred"] = predict(day5)
p = predict(test)
print(f"held-out days: log loss {log_loss(test.click, p):.4f}, "
      f"AUC {roc_auc_score(test.click, p):.4f}")
print(f"day 5:         log loss {log_loss(day5.click, day5.pred):.4f}, "
      f"AUC {roc_auc_score(day5.click, day5.pred):.4f}")
by_adv = day5.groupby("adv")[["pred", "click"]].sum()
by_adv["z"] = (by_adv.click - by_adv.pred) / np.sqrt(by_adv.pred)  # in Poisson units
held = test.assign(pred=p).groupby("adv")[["pred", "click"]].sum()
print("advertiser   day 5: predicted clicks  clicks  ratio      z   held-out ratio")
show = set(day5.adv.value_counts().index[:4]) | set(by_adv.index[by_adv.z.abs() > 3])
for a, r in by_adv.loc[sorted(show)].iterrows():
    print(f"{a:10d} {r.pred:24,.0f} {r.click:7,.0f} {r.pred / r.click:6.3f} {r.z:6.1f}"
          f" {held.pred[a] / held.click[a]:16.3f}")
day5["bin"] = np.digitize(day5.pred, [0.02, 0.04, 0.06, 0.09, 0.13])
for name, rows in (("adv 18", day5.adv == PLANTED), ("others", day5.adv != PLANTED)):
    rel = day5[rows].groupby("bin")[["pred", "click"]].mean()
    print(f"reliability, {name}: " + ", ".join(
        f"{r.pred:.3f}->{r.click:.3f}" for _, r in rel.iterrows()))
