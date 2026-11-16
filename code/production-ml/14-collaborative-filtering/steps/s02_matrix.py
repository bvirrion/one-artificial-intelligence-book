"""Collaborative filtering on the generated shop's catalogue (chapter 14)."""
import numpy as np
import scipy.sparse as sp
from lab.recsim import make_recsim

world = make_recsim(seed=0)  # generated: 5,000 users, 2,000 items, 120 days
log = world.log()


def matrix(frame):
    """The user-item matrix: views of each item by each user, summed."""
    return sp.csr_matrix((np.ones(len(frame)), (frame.user, frame.item)),
                         shape=(world.n_users, world.n_items))


R = matrix(log)
print(f"shape {R.shape[0]:,} x {R.shape[1]:,}; {R.nnz:,} pairs seen, a density of "
      f"{R.nnz / (R.shape[0] * R.shape[1]):.2%}")
print(f"items never viewed: {(np.asarray(R.sum(axis=0)).ravel() == 0).sum()}")
print(f"pairs viewed more than once: {(R.data > 1).mean():.1%}")
print(f"users with fewer than 5 items: {(np.diff(R.indptr) < 5).sum():,}")
