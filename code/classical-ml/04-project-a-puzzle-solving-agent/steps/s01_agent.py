import heapq
from collections import deque


class Problem:
    """What the agent needs to know about a puzzle, and nothing else."""

    def initial(self):
        raise NotImplementedError

    def actions(self, state):
        raise NotImplementedError

    def result(self, state, action):
        raise NotImplementedError

    def is_goal(self, state):
        raise NotImplementedError


def walk_back(parent, state):
    plan = []
    while parent[state] is not None:
        state, action = parent[state]
        plan.append(action)
    return plan[::-1]


def breadth_first(problem):
    start = problem.initial()
    frontier, parent, expanded = deque([start]), {start: None}, 0
    while frontier:
        state = frontier.popleft()
        if problem.is_goal(state):
            return walk_back(parent, state), {"expanded": expanded, "stored": len(parent)}
        expanded += 1
        for a in problem.actions(state):
            child = problem.result(state, a)
            if child not in parent:
                parent[child] = (state, a)
                frontier.append(child)
    return None, {"expanded": expanded, "stored": len(parent)}


def astar(problem, h):
    start = problem.initial()
    g, parent, expanded, tie = {start: 0}, {start: None}, 0, 0
    frontier = [(h(start), 0, start)]
    while frontier:
        _, _, state = heapq.heappop(frontier)
        if problem.is_goal(state):
            return walk_back(parent, state), {"expanded": expanded, "stored": len(parent)}
        expanded += 1
        for a in problem.actions(state):
            child = problem.result(state, a)
            cost = g[state] + 1
            if cost < g.get(child, 1 << 60):
                g[child], parent[child] = cost, (state, a)
                tie += 1
                heapq.heappush(frontier, (cost + h(child), tie, child))
    return None, {"expanded": expanded, "stored": len(parent)}


class Counter(Problem):
    """Reach a number from 1 by doubling or adding one: the smallest puzzle that fits the interface."""

    def __init__(self, target):
        self.target = target

    def initial(self):
        return 1

    def actions(self, state):
        return [a for a in ("+1", "x2") if self.result(state, a) <= self.target]

    def result(self, state, action):
        return state + 1 if action == "+1" else state * 2

    def is_goal(self, state):
        return state == self.target


if __name__ == "__main__":
    print(breadth_first(Counter(37)))
    print(astar(Counter(37), lambda state: 0))
