"""The weekend problem's counts: batches, negatives per item, and the spread of log q."""
import numpy as np
import ttkit as K

n, B = len(K.Y), 512
sizes = np.array([len(b) for b in np.array_split(np.arange(n), n // B)])
print(f"{n:,} examples in {len(sizes)} batches of {sizes.min()} to {sizes.max()}: "
      f"{(sizes == sizes.max()).sum()} of {sizes.max()}")
print(f"sum of size x (size - 1): {(sizes * (sizes - 1)).sum():,}")
neg, _ = K.negatives(batch=B)  # one epoch, the chapter's batches
order = np.argsort(-K.count, kind="stable")
for name, j in (("most popular item", order[0]), ("200th", order[199]), ("1,000th", order[999]),
                ("least popular with a positive", order[(K.count > 0).sum() - 1])):
    q = K.count[j] / n
    print(f"{name:30s} positives {K.count[j]:5d}, q = {q:.2e}, in-batch negatives {neg[j]:9,.0f},"
          f" full-softmax {n - K.count[j]:6,d}, chance in a batch of 512 {1 - (1 - q) ** B:.3f}")
ok = K.count > 0
print(f"items with a positive: {ok.sum():,}; log q from {np.log(K.count[ok].min() / n):.2f}"
      f" to {np.log(K.count.max() / n):.2f}; logits span at most 2 / tau = {2 / K.TAU:.0f}")
