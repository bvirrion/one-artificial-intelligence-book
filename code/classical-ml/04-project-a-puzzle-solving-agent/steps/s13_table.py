import time
import tracemalloc

from s01_agent import astar, breadth_first
from s02_eight import scramble
from s08_ida import ida
from s09_pattern import PATTERN, build, key
from s10_sudoku import Plain, Smallest, depth_first, make_puzzle
from s11_sudoku_cnf import dpll, encode


def measure(run):
    tracemalloc.start()
    begin = time.perf_counter()
    length, work = run()
    seconds = time.perf_counter() - begin
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    return length, work, peak, seconds


eight = scramble(3, 200, 4)
fifteen = scramble(4, 120, 1)
pattern = build(4, PATTERN)
clues, _ = make_puzzle(0, 24)


def stronger(state):
    return max(fifteen.manhattan(state), pattern[key(state, PATTERN)])


def graph(search, *args):
    plan, stats = search(*args)
    return len(plan), stats["expanded"]


def tree(puzzle, h):
    length, stats = ida(puzzle, h)
    return length, stats["expanded"]


def backtrack(problem):
    return 57, depth_first(problem)[1]


def formula():
    stats = {"decisions": 0, "forced": 0}
    dpll(encode(clues), stats)
    return 57, stats["decisions"] + stats["forced"]


ROWS = [
    ("8-puzzle", "breadth first", "yes", lambda: graph(breadth_first, eight)),
    ("8-puzzle", "A* misplaced", "yes", lambda: graph(astar, eight, eight.misplaced)),
    ("8-puzzle", "A* Manhattan", "yes", lambda: graph(astar, eight, eight.manhattan)),
    ("8-puzzle", "IDA* Manhattan", "yes", lambda: tree(eight, eight.manhattan)),
    ("15-puzzle", "A* Manhattan", "yes", lambda: graph(astar, fifteen, fifteen.manhattan)),
    ("15-puzzle", "IDA* Manhattan", "yes", lambda: tree(fifteen, fifteen.manhattan)),
    ("15-puzzle", "IDA* database", "yes", lambda: tree(fifteen, stronger)),
    ("Sudoku", "plain", "no claim", lambda: backtrack(Plain(clues))),
    ("Sudoku", "smallest domain", "no claim", lambda: backtrack(Smallest(clues))),
    ("Sudoku", "DPLL", "no claim", formula),
]
print(f"{'puzzle':10s} {'method':16s} {'length':>6s} {'work':>8s} {'peak MB':>8s} {'seconds':>8s}  optimal")
for puzzle, method, optimal, run in ROWS:
    length, work, peak, seconds = measure(run)
    print(f"{puzzle:10s} {method:16s} {length:6d} {work:8d} {peak:8.2f} {seconds:8.3f}  {optimal}")
