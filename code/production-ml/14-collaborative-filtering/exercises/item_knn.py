"""Item-item neighbours: an item's score is the sum of its cosine similarities, over
co-viewing users, with the items the user viewed."""
import cfkit as K
import numpy as np

B = K.B
co = (B.T @ B).toarray()
norm = np.sqrt(np.diag(co)) + 1e-9
sim = co / norm[:, None] / norm[None, :]  # cosine of the two items' columns of B
np.fill_diagonal(sim, 0)
X, Y = K.als(K.R)
print("model             recall at 20  true utility  in the top 100")
np.fill_diagonal(co, 0)
for name, scores in (("item neighbours", B[K.users] @ sim), ("co-view counts", B[K.users] @ co),
                     ("als, 16", K.scores_of(X, Y))):
    recall, utility, top = K.judge(np.asarray(scores))
    print(f"  {name:16s} {recall:12.4f} {utility:13.4f} {top:15.0%}")
