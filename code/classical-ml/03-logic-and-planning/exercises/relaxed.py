"""Exercise 6: the length of the plan with no delete lists, as a heuristic for A*."""
import heapq
import random

from common import step

s08 = step("s08_blocks")


def h_relaxed(state, goal, relaxed):
    return len(s08.forward_search(state, goal, relaxed)[0])


def astar(start, goal, actions, relaxed):
    tie = 0
    frontier, best, expanded = [(h_relaxed(start, goal, relaxed), 0, tie, start)], {start: 0}, 0
    while frontier:
        _, g, _, state = heapq.heappop(frontier)
        if g > best[state]:
            continue
        expanded += 1
        if goal <= state:
            return g, expanded
        for a in actions:
            if a.pre <= state:
                nxt = (state - a.delete) | a.add
                if g + 1 < best.get(nxt, 10**9):
                    best[nxt] = g + 1
                    tie += 1
                    heapq.heappush(frontier, (g + 1 + h_relaxed(nxt, goal, relaxed), g + 1, tie, nxt))
    return None, expanded


def random_stacks(blocks, rng):
    order = list(blocks)
    rng.shuffle(order)
    stacks = [""]
    for b in order:
        if stacks[-1] and rng.random() < 0.3:
            stacks.append("")
        stacks[-1] += b
    return stacks


def compare(blocks="ABCDE", count=10, seed=0):
    rng = random.Random(seed)
    actions = s08.make_actions(blocks)
    relaxed = [s08.Action(a.name, a.pre, a.add, frozenset()) for a in actions]
    blind = informed = 0
    for _ in range(count):
        start = s08.state_from(random_stacks(blocks, rng))
        goal = frozenset(f for f in s08.state_from(random_stacks(blocks, rng)) if f.startswith("on "))
        plan, e1 = s08.forward_search(start, goal, actions)
        cost, e2 = astar(start, goal, actions, relaxed)
        assert cost == len(plan)
        blind += e1
        informed += e2
    return blind / count, informed / count


if __name__ == "__main__":
    print("mean states expanded, breadth first and A*:", compare())
