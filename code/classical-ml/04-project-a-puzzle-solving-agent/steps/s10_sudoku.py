import random

from s01_agent import Problem

UNITS = (
    [[(r, c) for c in range(9)] for r in range(9)]
    + [[(r, c) for r in range(9)] for c in range(9)]
    + [[(R + r, C + c) for r in range(3) for c in range(3)] for R in (0, 3, 6) for C in (0, 3, 6)]
)
PEERS = {
    (r, c): {cell for unit in UNITS if (r, c) in unit for cell in unit} - {(r, c)} for r in range(9) for c in range(9)
}


def full_grid(rng):
    """A solved grid: a pattern, with digits, rows and columns shuffled inside their bands."""
    def pattern(r, c):
        return (3 * (r % 3) + r // 3 + c) % 9

    digits = rng.sample(range(1, 10), 9)
    rows = [g * 3 + r for g in rng.sample(range(3), 3) for r in rng.sample(range(3), 3)]
    cols = [g * 3 + c for g in rng.sample(range(3), 3) for c in rng.sample(range(3), 3)]
    return {(r, c): digits[pattern(rows[r], cols[c])] for r in range(9) for c in range(9)}


def valid(solution, clues):
    """An independent check: clues kept, and each unit holds 1 to 9."""
    return all(solution[cell] == digit for cell, digit in clues.items()) and all(
        sorted(solution[cell] for cell in unit) == list(range(1, 10)) for unit in UNITS
    )


class Plain(Problem):
    """Fill the first empty cell with any digit that no peer has."""

    def __init__(self, clues):
        self.clues = dict(clues)

    def initial(self):
        return tuple(sorted(self.clues.items()))

    def next_cell(self, grid):
        return next((r, c) for r in range(9) for c in range(9) if (r, c) not in grid)

    def actions(self, state):
        grid = dict(state)
        cell = self.next_cell(grid)
        used = {grid[p] for p in PEERS[cell] if p in grid}
        return [(cell, d) for d in range(1, 10) if d not in used]

    def result(self, state, action):
        return tuple(sorted(state + (action,)))

    def is_goal(self, state):
        return len(state) == 81


def depth_first(problem, limit=None):
    """The same interface, a third solver: go deep, and stop at a limit if there is one."""
    tries = 0

    def go(state):
        nonlocal tries
        if problem.is_goal(state):
            return state
        for a in problem.actions(state):
            tries += 1
            if limit is not None and tries > limit:
                raise TimeoutError
            found = go(problem.result(state, a))
            if found:
                return found
        return None

    try:
        return go(problem.initial()), tries
    except TimeoutError:
        return None, tries


class Smallest(Plain):
    """Same actions and result; the next cell is the one with the fewest digits left."""

    def next_cell(self, grid):
        def left(cell):
            return 9 - len({grid[p] for p in PEERS[cell] if p in grid})

        return min(((r, c) for r in range(9) for c in range(9) if (r, c) not in grid), key=left)


def unique_count(clues, cap=2):
    """How many solutions, up to the cap, by the smallest-domain search."""
    problem, found = Smallest(clues), 0

    def go(state):
        nonlocal found
        if problem.is_goal(state):
            found += 1
            return
        for a in problem.actions(state):
            go(problem.result(state, a))
            if found >= cap:
                return

    go(problem.initial())
    return found


def make_puzzle(seed, target):
    """Remove clues from a full grid while the solution stays unique, stopping at the target."""
    rng = random.Random(seed)
    grid = full_grid(rng)
    clues = dict(grid)
    for cell in rng.sample(sorted(grid), 81):
        if len(clues) <= target:
            break
        trial = {k: v for k, v in clues.items() if k != cell}
        if unique_count(trial) == 1:
            clues = trial
    return clues, grid


if __name__ == "__main__":
    print("seed  clues  plain tries  smallest domain tries")
    for seed in range(6):
        clues, grid = make_puzzle(seed, 24)
        plain, a = depth_first(Plain(clues), limit=2_000_000)
        solved, b = depth_first(Smallest(clues))
        assert valid(dict(solved), clues)
        shown = f"{a}" if plain else f"over {a - 1}"
        print(f"{seed:4d} {len(clues):6d} {shown:>12s} {b:22d}", flush=True)
