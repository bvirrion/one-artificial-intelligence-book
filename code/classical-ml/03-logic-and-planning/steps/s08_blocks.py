from collections import deque, namedtuple

Action = namedtuple("Action", "name pre add delete")


def make_actions(blocks):
    """Every move of a clear block from a support to a clear support, or to the table."""
    actions = []
    for x in blocks:
        supports = [b for b in blocks if b != x] + ["table"]
        for src in supports:
            for dst in supports:
                if src != dst:
                    pre = {f"on {x} {src}", f"clear {x}"} | ({f"clear {dst}"} if dst != "table" else set())
                    add = {f"on {x} {dst}"} | ({f"clear {src}"} if src != "table" else set())
                    delete = {f"on {x} {src}"} | ({f"clear {dst}"} if dst != "table" else set())
                    actions.append(Action(f"{x}:{src}>{dst}", frozenset(pre), frozenset(add), frozenset(delete)))
    return actions


def state_from(stacks):
    """Stacks are strings written from the table up: "AC" is C on A on the table."""
    facts = set()
    for stack in stacks:
        below = "table"
        for block in stack:
            facts.add(f"on {block} {below}")
            below = block
        facts.add(f"clear {below}")
    return frozenset(facts)


def forward_search(start, goal, actions):
    """Breadth-first search over states: the fewest actions, as in the first chapter's maze."""
    frontier, parent, expanded = deque([start]), {start: None}, 0
    while frontier:
        state = frontier.popleft()
        expanded += 1
        if goal <= state:
            plan = []
            while parent[state]:
                state, name = parent[state]
                plan.append(name)
            return plan[::-1], expanded
        for a in actions:
            if a.pre <= state:
                next_state = (state - a.delete) | a.add
                if next_state not in parent:
                    parent[next_state] = (state, a.name)
                    frontier.append(next_state)
    return None, expanded


def execute(plan, start, goal, actions):
    """Run a plan in the true rules. The answer is a reason, or "ok"."""
    by_name = {a.name: a for a in actions}
    state = start
    for name in plan:
        a = by_name[name]
        if not a.pre <= state:
            return f"{name}: needs {sorted(a.pre - state)}"
        state = (state - a.delete) | a.add
    return "ok" if goal <= state else f"goal not reached: missing {sorted(goal - state)}"


BLOCKS = "ABC"
START = state_from(["AC", "B"])
GOAL = frozenset({"on A B", "on B C"})
if __name__ == "__main__":
    actions = make_actions(BLOCKS)
    plan, expanded = forward_search(START, GOAL, actions)
    print(len(actions), "actions;", "plan:", plan, " states expanded:", expanded)
    print("check:", execute(plan, START, GOAL, actions))
