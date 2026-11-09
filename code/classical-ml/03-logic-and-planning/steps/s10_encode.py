from s04_dpll import dpll
from s08_blocks import BLOCKS, GOAL, START, execute, make_actions


def encode(start, goal, actions, horizon, frame_axioms=True):
    """One formula: "a plan of this many steps exists". Its variables are facts and actions at each time."""
    number = {}

    def var(*key):
        return number.setdefault(key, len(number) + 1)

    facts = sorted({f for a in actions for f in a.pre | a.add | a.delete})
    clauses = [[var(f, 0) if f in start else -var(f, 0)] for f in facts]
    clauses += [[var(f, horizon)] for f in goal]
    for t in range(horizon):
        clauses.append([var(a.name, t) for a in actions])
        for i, a in enumerate(actions):
            clauses += [[-var(a.name, t), -var(b.name, t)] for b in actions[i + 1 :]]
            clauses += [[-var(a.name, t), var(f, t)] for f in a.pre]
            clauses += [[-var(a.name, t), var(f, t + 1)] for f in a.add]
            clauses += [[-var(a.name, t), -var(f, t + 1)] for f in a.delete]
        if frame_axioms:
            for f in facts:
                clauses.append([-var(f, t), var(f, t + 1)] + [var(a.name, t) for a in actions if f in a.delete])
                clauses.append([var(f, t), -var(f, t + 1)] + [var(a.name, t) for a in actions if f in a.add])
    return clauses, number


def plan_with(start, goal, actions, horizon, frame_axioms=True):
    clauses, number = encode(start, goal, actions, horizon, frame_axioms)
    stats = {"decisions": 0, "forced": 0}
    model = dpll(clauses, stats)
    if model is None:
        return None, clauses, number, stats
    true_vars = {lit for lit in model if lit > 0}
    plan = [a.name for t in range(horizon) for a in actions if number[(a.name, t)] in true_vars]
    return plan, clauses, number, stats


if __name__ == "__main__":
    actions = make_actions(BLOCKS)
    for horizon in range(1, 6):
        plan, clauses, number, stats = plan_with(START, GOAL, actions, horizon)
        size = f"{len(number)} variables, {len(clauses)} clauses"
        print(f"{horizon} steps: {size}, {stats['decisions']} decisions:", plan)
        if plan:
            print("check:", execute(plan, START, GOAL, actions))
            break
