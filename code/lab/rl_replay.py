"""A uniform replay buffer, taught in Book 4, chapter 7, and used again in chapter 12."""

import numpy as np


class ReplayBuffer:
    """The last capacity transitions, in preallocated arrays. An empty action_shape means whole actions."""

    def __init__(self, capacity, obs_shape, action_shape, seed):
        self.capacity, self.size, self.next = capacity, 0, 0
        self.s = np.zeros((capacity, *obs_shape), np.float32)
        self.a = np.zeros((capacity, *action_shape), np.int64 if action_shape == () else np.float32)
        self.r = np.zeros(capacity, np.float32)
        self.s2 = np.zeros((capacity, *obs_shape), np.float32)
        self.terminated = np.zeros(capacity, np.float32)
        self.rng = np.random.default_rng(seed)

    def add(self, s, a, r, s2, terminated):
        i = self.next
        self.s[i], self.a[i], self.r[i], self.s2[i], self.terminated[i] = s, a, r, s2, terminated
        self.next = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        i = self.rng.integers(0, self.size, n)
        return self.s[i], self.a[i], self.r[i], self.s2[i], self.terminated[i]
