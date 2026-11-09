import time

from s08_blocks import execute, forward_search, make_actions, state_from
from s10_encode import plan_with


def tower(n):
    """Reverse a tower of n blocks."""
    blocks = "ABCDEFGH"[:n]
    goal = frozenset(f"on {blocks[i + 1]} {blocks[i]}" for i in range(n - 1))
    return blocks[::-1], state_from([blocks[::-1]]), goal


print("blocks  actions  plan  expanded  clauses  decisions  seconds search / SAT")
for n in (3, 4, 5):
    blocks, start, goal = tower(n)
    actions = make_actions(blocks)
    begin = time.perf_counter()
    plan, expanded = forward_search(start, goal, actions)
    middle = time.perf_counter()
    found, clauses, number, stats = plan_with(start, goal, actions, len(plan))
    end = time.perf_counter()
    assert execute(found, start, goal, actions) == "ok"
    print(f"{n:6d} {len(actions):8d} {len(plan):5d} {expanded:9d} {len(clauses):8d} {stats['decisions']:10d}"
          f"  {middle - begin:.4f} / {end - middle:.4f}")
