from s08_blocks import BLOCKS, GOAL, START, Action, execute, forward_search, make_actions

true_rules = make_actions(BLOCKS)
broken = [Action(a.name, a.pre, a.add, frozenset()) for a in true_rules]
plan, expanded = forward_search(START, GOAL, broken)
print("plan:", plan, " states expanded:", expanded, " length:", len(plan))
state = START
for name in plan:
    a = next(a for a in broken if a.name == name)
    state = (state - a.delete) | a.add
print("final state:", sorted(f for f in state if f.startswith("on ")))
print("in the true rules:", execute(plan, START, GOAL, true_rules))
