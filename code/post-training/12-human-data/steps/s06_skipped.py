import numpy as np
from lab import raters as R
from lab.rm_trials import chapter_pairs

pairs, _ = chapter_pairs(1)
true = R.truth(pairs)
# rater 2 skips 1 item in 10
raters = [R.Rater(a, skip=0.1 if i == 2 else 0.0) for i, a in enumerate(R.PANEL)]
full = R.RaterPanel(raters, seed=1).label(pairs)
# The vendor sends, for each rater, the labels it gave, in item order; rater 2's list is
# shorter.
delivered = [row[row != R.SKIP].tolist() for row in full]
print("labels delivered per rater:", [len(d) for d in delivered])
try:
    labels = np.array(delivered)
    onehot = np.stack([labels == 0, labels == 1], axis=-1).astype(float)
except ValueError as e:
    print("stopped:", str(e).split(". ")[0])
# The fix: the vendor must say which item each label is for. Put every label at its item, SKIP
# elsewhere, and leave skipped cells out of both steps of EM: a missing label is evidence of
# nothing.
labels = full  # rebuilt from (item, label) records: SKIP where none was given
R_, N = labels.shape
# a skipped cell is all zeros
onehot = np.stack([labels == 0, labels == 1], axis=-1).astype(float)

post = np.eye(2)[(2 * (labels == 1).sum(0) > (labels != R.SKIP).sum(0)).astype(int)]
for _ in range(50):
    prior = post.mean(0)
    conf = np.einsum("nk,rnl->rkl", post, onehot) + 0.01  # counts: truth k, said l
    conf /= conf.sum(2, keepdims=True)
    log = np.log(prior) + np.einsum("rnl,rkl->nk", onehot, np.log(conf))
    post = np.exp(log - log.max(1, keepdims=True))
    post /= post.sum(1, keepdims=True)

estimated = (conf[:, [0, 1], [0, 1]] * prior).sum(1)
given = labels != R.SKIP
print("rater  labelled  true accuracy  estimated")
for r in range(R_):
    print(f"{r:5d}  {given[r].sum():8d}  "
          f"{(labels[r][given[r]] == true[given[r]]).mean():13.3f}  {estimated[r]:9.3f}")
print(f"labels right: Dawid-Skene {(post.argmax(1) == true).mean():.4f}")
