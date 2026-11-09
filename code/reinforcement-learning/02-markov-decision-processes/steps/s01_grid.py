import numpy as np

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
SIZE, START = 5, 20
PRIZES = {10: 5.0, 4: 7.0}  # the near prize and the far prize


class Grid:
    """A 5 by 5 grid. A state is row * 5 + column. A wall leaves you in place."""

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.s = START
        return self.s

    def step(self, a):
        row, col = divmod(self.s, SIZE)
        row = min(max(row + MOVES[a][0], 0), SIZE - 1)
        col = min(max(col + MOVES[a][1], 0), SIZE - 1)
        self.s = row * SIZE + col
        reward = PRIZES.get(self.s, 0.0)
        return self.s, reward, self.s in PRIZES, False, {}


def show():
    """The grid: S the start, n the near prize, F the far prize."""
    marks = {START: "S", 10: "n", 4: "F"}
    for row in range(SIZE):
        print(" ".join(marks.get(row * SIZE + col, ".") for col in range(SIZE)))


show()
env = Grid()
s = env.reset(seed=0)
for t in range(8):
    a = int(env.rng.integers(4))
    s, r, terminated, truncated, info = env.step(a)
    print(f"t={t} action {'URDL'[a]} -> state {s:2d}, reward {r}, terminated {terminated}")
    if terminated:
        break
