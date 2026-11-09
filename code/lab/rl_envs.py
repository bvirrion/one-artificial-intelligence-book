"""Small environments for reinforcement learning, taught in Book 4, chapter 6.

The interface: reset(seed) -> obs, and step(a) -> (obs, reward, terminated, truncated, info).
terminated stops the bootstrap, and truncated does not.
"""

import random

import numpy as np

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left


class GridWorld:
    """Cells are numbered row * cols + col. A cell in rewards pays on entry and ends the episode.

    A cell in traps pays on entry and returns to the start, and the episode goes on.
    With chance slip, a uniformly random move happens instead of the chosen one.
    """

    n_actions = 4

    def __init__(self, rows, cols, walls=(), rewards=None, slip=0.0, start=(0, 0), limit=None, cost=0.0, traps=None):
        self.rows, self.cols, self.n_states = rows, cols, rows * cols
        self.walls = {self.cell(*w) for w in walls}
        self.rewards = {self.cell(*k): v for k, v in (rewards or {}).items()}
        self.traps = {self.cell(*k): v for k, v in (traps or {}).items()}
        self.slip, self.start, self.limit, self.cost = slip, self.cell(*start), limit, cost
        self.rng = random.Random(0)
        self.s, self.t = self.start, 0

    def cell(self, row, col):
        return row * self.cols + col

    def land(self, s, a):
        """Where a move really goes, with no slip: (next cell, reward, terminated)."""
        row = min(max(s // self.cols + MOVES[a][0], 0), self.rows - 1)
        col = min(max(s % self.cols + MOVES[a][1], 0), self.cols - 1)
        to = self.cell(row, col)
        if to in self.walls:
            to = s
        if to in self.traps:
            return self.start, self.traps[to], False
        if to in self.rewards:
            return to, self.rewards[to], True
        return to, self.cost, False

    def reset(self, seed=None):
        if seed is not None:
            self.rng = random.Random(seed)
        self.s, self.t = self.start, 0
        return self.s

    def step(self, a):
        if self.slip and self.rng.random() < self.slip:
            a = self.rng.randrange(4)
        self.s, reward, terminated = self.land(self.s, a)
        self.t += 1
        truncated = self.limit is not None and self.t >= self.limit and not terminated
        return self.s, reward, terminated, truncated, {}

    def arrays(self):
        """The model: P[s, a, s'], r[s, a], and which cells are terminal."""
        P = np.zeros((self.n_states, 4, self.n_states))
        r = np.zeros((self.n_states, 4))
        terminal = np.zeros(self.n_states, bool)
        for s in self.rewards:
            terminal[s] = True
            P[s, :, s] = 1.0
        for s in range(self.n_states):
            if not terminal[s]:
                for a in range(4):
                    for b in range(4):
                        chance = self.slip / 4 + (1 - self.slip) * (a == b)
                        to, reward, _ = self.land(s, b)
                        P[s, a, to] += chance
                        r[s, a] += chance * reward
        return P, r, terminal


class CliffWalk(GridWorld):
    """Example 6.6 of Sutton and Barto: the cliff of Book 4, chapter 5."""

    def __init__(self, slip=0.0, limit=None):
        traps = {(3, c): -100.0 for c in range(1, 11)}
        super().__init__(4, 12, rewards={(3, 11): -1.0}, slip=slip, start=(3, 0), limit=limit, cost=-1.0, traps=traps)
