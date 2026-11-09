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


RAIN_WETS = ("implies", "rain", "wet")
print(holds(RAIN_WETS, {"rain": True, "wet": False}))
print(holds(RAIN_WETS, {"rain": False, "wet": False}))
