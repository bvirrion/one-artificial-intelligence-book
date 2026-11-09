from s08_blocks import BLOCKS, GOAL, START, execute, make_actions
from s10_encode import plan_with

actions = make_actions(BLOCKS)
for horizon in range(1, 4):
    plan, clauses, number, stats = plan_with(START, GOAL, actions, horizon, frame_axioms=False)
    print(f"{horizon} steps, no frame axioms: {len(clauses)} clauses, {stats['decisions']} decisions:", plan)
    if plan:
        print("check:", execute(plan, START, GOAL, actions))
        break
