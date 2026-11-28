import numpy as np


class WindowCache:
    """Keys and values of the last W positions only, in a ring of W slots: memory
    stays W rows whatever the length. Each slot remembers its absolute position."""

    def __init__(self, W, d):
        self.K, self.V = np.zeros((W, d)), np.zeros((W, d))
        self.pos = np.full(W, -1)  # -1: an empty slot
        self.W, self.t = W, 0

    def step(self, q, k, v):
        """Add one position's key and value, then attend from its query to the
        positions t - W + 1 .. t."""
        slot = self.t % self.W  # overwrite the oldest entry
        self.K[slot], self.V[slot], self.pos[slot] = k, v, self.t
        self.t += 1
        live = self.pos >= 0  # slot order does not matter: attention is a set operation
        s = self.K[live] @ q / np.sqrt(len(q))
        p = np.exp(s - s.max())
        return p / p.sum() @ self.V[live]
