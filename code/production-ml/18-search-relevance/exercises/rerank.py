"""A second stage: LambdaMART (chapter 16) reorders score fusion's first 50 items, with
the two retrievers' scores, their ranks and the item's length as features; trained on
the fresh queries, tested on the test queries."""
import lightgbm as lgb
import numpy as np
import skit as K
from lab.rankmetrics import ndcg_at_k

DEPTH = 50


def candidates(lex, den, w):
    fused = w * K.minmax(lex) + (1 - w) * K.minmax(den)
    top = np.argsort(-fused, axis=1, kind="stable")[:, :DEPTH]
    feats = [np.take_along_axis(x, top, axis=1) for x in
             (lex, den, K.minmax(lex), K.minmax(den), fused, K.ranks(lex), K.ranks(den))]
    feats.append(K.length[top])
    return top, np.stack(feats, axis=-1)


top_f, x_f = candidates(K.f_lex, K.f_den, K.w)
y_f = np.take_along_axis(K.fresh_grade, top_f, axis=1)
model = lgb.LGBMRanker(objective="lambdarank", n_estimators=200, learning_rate=0.05,
                       num_leaves=15, n_jobs=1, deterministic=True, force_row_wise=True,
                       verbose=-1).fit(x_f.reshape(-1, x_f.shape[-1]), y_f.ravel(),
                                       group=[DEPTH] * len(top_f))
top, x = candidates(K.lex, K.den, K.w)
y = np.take_along_axis(K.grade, top, axis=1)
pred = model.predict(x.reshape(-1, x.shape[-1])).reshape(top.shape)
print(f"first {DEPTH} by score fusion hold an item graded 3 for "
      f"{(y == 3).any(axis=1).mean():.1%} of the test queries")
for name, order in (("score fusion", np.arange(DEPTH)[None, :].repeat(len(top), 0)),
                    ("reranked", np.argsort(-pred, axis=1, kind="stable"))):
    ranked = np.take_along_axis(y, order, axis=1)
    rr = (1 / (1 + np.argmax(ranked == 3, axis=1)) * (ranked == 3).any(axis=1))
    nd = ndcg_at_k(2.0 ** ranked - 1, 10, ideal=2.0 ** K.grade - 1)
    by = ", ".join(f"{k} {rr[K.kind == k].mean():.3f}" for k in K.KINDS)
    print(f"{name:13s} MRR {rr.mean():.3f}  nDCG@10 {nd.mean():.3f}   ({by})")
