import resource

from s01_agent import astar
from s02_eight import scramble

resource.setrlimit(resource.RLIMIT_AS, (1_000_000_000, 1_000_000_000))
print("scramble  length  expanded  stored")
for moves in (40, 80, 120, 160, 200, 1000):
    puzzle = scramble(4, moves, 1)
    plan, stats = None, None
    try:
        plan, stats = astar(puzzle, puzzle.manhattan)
    except MemoryError:
        pass
    if plan is None:
        print(f"{moves:8d}  MemoryError at the limit of 1 GB")
    else:
        print(f"{moves:8d} {len(plan):7d} {stats['expanded']:9d} {stats['stored']:7d}")
