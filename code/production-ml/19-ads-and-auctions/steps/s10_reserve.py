"""Sponsored listings on the generated shop: predicting clicks (chapter 19)."""
import zlib

import numpy as np
from adshop import N_ADV, SLOTS, advertisers, auctions, impressions, true_ctr
from lab.recsim import CATEGORIES, examination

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
half = day5.iloc[: len(day5) // 2].groupby("adv")[["pred", "click"]].sum()
fix = ((half.click + 100) / (half.pred + 100)).reindex(range(N_ADV), fill_value=1.0)
ctx, cand, listing, value = auctions(20_000, seed=3)  # searches later on day 5
q_model = np.stack([predict(ctx.assign(adv=cand[:, j], listing=listing[:, j], pos=0))
                    for j in range(cand.shape[1])], axis=1)  # top-slot pCTR
q_fix = q_model * fix.to_numpy()[cand]  # recalibrated on the morning's clicks
q_true = true_ctr(ctx, cand, listing, drift=0.2)  # known to the simulator only
THETA = examination(np.arange(SLOTS))  # chapter 16's examination of each slot


def gsp(bid, q, reserve=0.0, slots=SLOTS):
    """Generalised second price: rank by bid times pCTR; the ad in slot k pays, per
    click, the least bid that keeps its rank (the next ad's bid times pCTR over its own
    pCTR), and at least the reserve. Each slot's candidate (-1 if empty) and price."""
    score = np.where(bid >= reserve, bid * q, 0.0)
    order = np.argsort(-score, axis=1, kind="stable")
    ranked = np.take_along_axis(score, order, axis=1)
    own_q = np.take_along_axis(q, order, axis=1)[:, :slots]
    win = np.where(ranked[:, :slots] > 0, order[:, :slots], -1)
    price = np.maximum(reserve, ranked[:, 1:slots + 1] / own_q)
    return win, np.where(win >= 0, price, 0.0)


def outcome(win, price):
    """Per search, at the true rates: clicks, the shop's revenue, the surplus."""
    rows, k = np.arange(len(win))[:, None], np.maximum(win, 0)
    clicks = np.where(win >= 0, THETA[: win.shape[1]] * q_true[rows, k], 0.0)
    pay = clicks * price
    surplus = clicks * value[rows, k] - pay
    return clicks.sum(axis=1), pay.sum(axis=1), surplus.sum(axis=1)


print("reserve per click   revenue   clicks   searches with an ad   slots filled")
sweep = []
for reserve in np.round(np.arange(0.0, 2.51, 0.1), 2):
    win, price = gsp(value, q_fix, reserve)
    clicks, revenue, _ = outcome(win, price)
    sweep.append(1000 * revenue.mean())
    if reserve <= 1 or round(reserve * 10) % 5 == 0:
        print(f"${reserve:4.2f} {sweep[-1]:20.2f} {1000 * clicks.mean():8.1f}"
              f" {(win[:, 0] >= 0).mean():17.1%} {(win >= 0).mean():14.1%}")
print(f"best reserve ${0.1 * np.argmax(sweep):.2f}: revenue {max(sweep):.2f} against "
      f"{sweep[0]:.2f} without")
