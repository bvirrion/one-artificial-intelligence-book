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


win, price = gsp(value, q_fix)  # every advertiser bids its value
print(f"search 0, {ctx['query'][0]}: candidates {cand[0]}, values {value[0]}")
print(f"  pCTR {np.round(q_fix[0], 4)}, bid x pCTR {np.round(value[0] * q_fix[0], 4)}")
print(f"  slots won by {cand[0, win[0]]}, prices per click {np.round(price[0], 2)}")
clicks, revenue, surplus = outcome(win, price)
print(f"per 1,000 searches: {1000 * clicks.mean():.1f} clicks, revenue "
      f"${1000 * revenue.mean():.2f}, advertisers' surplus "
      f"${1000 * surplus.mean():.2f}")


def surplus_of(j, bid):
    """Candidate j's surplus in each search, at the true rates, given all bids."""
    win, price = gsp(bid, q_fix)
    clicks = THETA * q_true[:, [j]]
    return np.where(win == j, clicks * (value[:, [j]] - price), 0.0).sum(axis=1)


gain, best = np.zeros(len(value)), np.zeros((len(value), 2))
for j in range(cand.shape[1]):
    truthful = surplus_of(j, value)
    for m in np.round(np.arange(0.0, 2.01, 0.05), 2):
        bid = value.copy()
        bid[:, j] = m * value[:, j]
        better = surplus_of(j, bid) - truthful > gain + 1e-12
        gain[better] = (surplus_of(j, bid) - truthful)[better]
        best[better] = j, m
print(f"searches where some advertiser gains by not bidding its value: "
      f"{(gain > 0).mean():.1%}; mean gain ${gain[gain > 0].mean():.4f} per search")
r = int(np.argmax(gain > 0))
j, m = int(best[r, 0]), best[r, 1]
bid = value[r].copy()
bid[j] *= m
for name, b in (("bids its value", value[r]), (f"bids {m:.2f} of it", bid)):
    w, p = gsp(b[None, :], q_fix[r][None, :])
    k = int(np.flatnonzero(w[0] == j)[0])  # the slot it takes, from 0
    earn = THETA[k] * q_true[r, j] * (value[r, j] - p[0, k])
    print(f"search {r}, advertiser {cand[r, j]} {name}: slot {k + 1}, "
          f"price ${p[0, k]:.2f} per click, surplus ${earn:.4f}")
