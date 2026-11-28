import numpy as np


class Replay:
    """The last `capacity` transitions in a ring of preallocated arrays."""

    def __init__(self, capacity, obs_dim, seed):
        self.capacity, self.size, self.next = capacity, 0, 0
        self.s = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.s2 = np.zeros((capacity, obs_dim), np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.rng = np.random.default_rng(seed)

    def add(self, s, a, r, s2, done):
        i = self.next  # the oldest slot once the ring is full
        self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i] = s, a, r, s2, done
        self.next = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        i = self.rng.integers(0, self.size, n)  # only filled slots
        return self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i]
