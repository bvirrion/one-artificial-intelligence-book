"""SASRec's protocol: rank the true next item among 100 sampled items instead of all."""
import numpy as np
import skit as K

rng = np.random.default_rng(0)
n = len(K.held)
negatives = rng.integers(0, K.world.n_items - 1, (n, 100))
negatives += negatives >= K.held[:, None]  # 100 random items, never the true one
print("model                      recall at 10: all 2,000 items   among 101 items")
for name, score in (("best sellers", np.tile(K.popularity, (n, 1)).astype(float)),
                    ("factorisation, folded in", K.mf(K.history)),
                    ("item transitions", K.transitions(K.history)),
                    ("transformer", K.scores(K.model, K.history))):
    full = K.judge(score)[0]
    mine = np.take_along_axis(score, K.held[:, None], 1)
    rank = (np.take_along_axis(score, negatives, 1) > mine).sum(1)
    print(f"{name:26s} {full:30.4f} {(rank < 10).mean():17.4f}")
