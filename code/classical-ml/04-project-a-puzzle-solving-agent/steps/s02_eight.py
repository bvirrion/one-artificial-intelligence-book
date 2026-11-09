import random

from s01_agent import Problem, astar, breadth_first


class Sliding(Problem):
    """An n by n sliding puzzle. A state is a tuple of tiles read row by row, with 0 for the blank."""

    def __init__(self, n, start):
        self.n, self.start = n, tuple(start)
        self.goal = tuple(range(1, n * n)) + (0,)
        self.where = {tile: (i // n, i % n) for i, tile in enumerate(self.goal)}

    def initial(self):
        return self.start

    def actions(self, state):
        """The moves of the blank."""
        row, col = state.index(0) // self.n, state.index(0) % self.n
        moves = []
        if row > 0:
            moves.append("U")
        if row < self.n - 1:
            moves.append("D")
        if col > 0:
            moves.append("L")
        if col < self.n - 1:
            moves.append("R")
        return moves

    def result(self, state, action):
        blank = state.index(0)
        other = blank + {"U": -self.n, "D": self.n, "L": -1, "R": 1}[action]
        tiles = list(state)
        tiles[blank], tiles[other] = tiles[other], tiles[blank]
        return tuple(tiles)

    def is_goal(self, state):
        return state == self.goal

    def misplaced(self, state):
        return sum(tile != 0 and tile != self.goal[i] for i, tile in enumerate(state))

    def manhattan(self, state):
        total = 0
        for i, tile in enumerate(state):
            if tile:
                row, col = self.where[tile]
                total += abs(i // self.n - row) + abs(i % self.n - col)
        return total


def scramble(n, moves, seed):
    """Random moves from the goal, so that the start is always solvable."""
    rng = random.Random(seed)
    puzzle = Sliding(n, tuple(range(1, n * n)) + (0,))
    state = puzzle.goal
    for _ in range(moves):
        state = puzzle.result(state, rng.choice(puzzle.actions(state)))
    return Sliding(n, state)


if __name__ == "__main__":
    puzzle = scramble(3, 200, seed=4)
    print("start:", puzzle.start)
    for name, run in (
        ("breadth first", lambda: breadth_first(puzzle)),
        ("misplaced tiles", lambda: astar(puzzle, puzzle.misplaced)),
        ("Manhattan", lambda: astar(puzzle, puzzle.manhattan)),
    ):
        plan, stats = run()
        print(f"{name:16s} length {len(plan):2d}  expanded {stats['expanded']:6d}  stored {stats['stored']:6d}")
