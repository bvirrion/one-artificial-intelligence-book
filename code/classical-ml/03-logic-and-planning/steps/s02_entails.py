import itertools


def holds(formula, world):
    """A formula is a variable name, or a tuple: ("not", f), ("and", f, g), ("or", f, g), ("implies", f, g)."""
    if isinstance(formula, str):
        return world[formula]
    op = formula[0]
    if op == "not":
        return not holds(formula[1], world)
    if op == "and":
        return holds(formula[1], world) and holds(formula[2], world)
    if op == "or":
        return holds(formula[1], world) or holds(formula[2], world)
    if op == "implies":
        return not holds(formula[1], world) or holds(formula[2], world)
    raise ValueError(op)


def variables(formula):
    if isinstance(formula, str):
        return {formula}
    return set().union(*(variables(part) for part in formula[1:]))


def entails(premises, conclusion):
    """True if the conclusion holds in every world where all the premises hold. Also returns the rows read."""
    names = sorted(set().union(variables(conclusion), *(variables(p) for p in premises)))
    rows = 0
    for values in itertools.product([False, True], repeat=len(names)):
        rows += 1
        world = dict(zip(names, values, strict=True))
        if all(holds(p, world) for p in premises) and not holds(conclusion, world):
            return False, rows
    return True, rows


RULES = [("implies", "rain", "wet"), ("implies", "wet", "slippery"), "rain"]
print("slippery:", entails(RULES, "slippery"))
print("wet from slippery alone:", entails([("implies", "wet", "slippery"), "slippery"], "wet"))
