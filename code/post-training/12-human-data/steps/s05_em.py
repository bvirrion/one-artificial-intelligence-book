import numpy as np
from lab import raters as R
from lab.rm_trials import chapter_pairs

pairs, _ = chapter_pairs(1)
true = R.truth(pairs)
labels = R.RaterPanel(R.PANEL, seed=1).label(pairs)  # raters x items, 1 if the rater prefers a
R_, N = labels.shape
# raters x items x what it said
onehot = np.stack([labels == 0, labels == 1], axis=-1).astype(float)

# Dawid and Skene: each rater has a confusion matrix, P(says l | truth k); the truth is hidden.
# Start from the majority vote, then alternate: estimate the matrices from the current beliefs
# (M), and the beliefs from the matrices (E), until they settle.
# items x 2: belief about each item's truth
post = np.eye(2)[(labels.sum(0) > R_ / 2).astype(int)]
for _ in range(50):
    prior = post.mean(0)
    conf = np.einsum("nk,rnl->rkl", post, onehot) + 0.01  # counts: truth k, said l
    conf /= conf.sum(2, keepdims=True)
    log = np.log(prior) + np.einsum("rnl,rkl->nk", onehot, np.log(conf))
    post = np.exp(log - log.max(1, keepdims=True))
    post /= post.sum(1, keepdims=True)

estimated = (conf[:, [0, 1], [0, 1]] * prior).sum(1)
print("rater  true accuracy  estimated  P(says a | a)  P(says b | b)")
for r in range(R_):
    print(f"{r:5d}  {(labels[r] == true).mean():13.3f}  {estimated[r]:9.3f}  "
          f"{conf[r, 1, 1]:13.3f}"
          f"  {conf[r, 0, 0]:13.3f}")
em = post.argmax(1)
print(f"labels right: majority {((labels.sum(0) > 2.5) == true).mean():.4f}, Dawid-Skene "
      f"{(em == true).mean():.4f}")
print(f"items on which they differ: {((labels.sum(0) > 2.5) != em).sum()}")
