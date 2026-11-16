"""The weekend problem: each retriever's MRR by kind of query, and the MRR of test sets
with other mixes of kinds, drawn from the 1,000 test queries."""
import numpy as np
import skit as K

fusion_name = next(n for n in K.scores if n.startswith("score fusion"))
names = ["BM25, spelling fixed", "dense", fusion_name, "reciprocal rank fusion"]
by_kind = {n: [K.judge(K.scores[n][K.kind == k], K.grade[K.kind == k])[0]
               for k in K.KINDS] for n in names}
print("MRR by kind" + " " * 18 + "".join(f"{k:>11s}" for k in K.KINDS))
for n in names:
    print(f"{n:29s}" + "".join(f"{v:11.3f}" for v in by_kind[n]))
rng = np.random.default_rng(0)
print("share of model queries (rest paraphrase)   BM25   dense   fusion    RRF")
for share in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
    n_model = int(round(200 * share))
    rows = np.concatenate([rng.choice(np.flatnonzero(K.kind == "model"), n_model, False),
                           rng.choice(np.flatnonzero(K.kind == "paraphrase"), 200 - n_model,
                                      False)])
    m = [K.judge(K.scores[n][rows], K.grade[rows])[0] for n in names]
    print(f"{share:40.1f} {m[0]:6.3f} {m[1]:7.3f} {m[2]:8.3f} {m[3]:6.3f}")
