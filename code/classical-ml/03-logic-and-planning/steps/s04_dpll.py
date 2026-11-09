def simplify(clauses, literal):
    """Make the literal true: drop the clauses it satisfies, cut its negation out of the rest."""
    out = []
    for clause in clauses:
        if literal in clause:
            continue
        rest = [lit for lit in clause if lit != -literal]
        if not rest:
            return None
        out.append(rest)
    return out


def dpll(clauses, stats, model=()):
    while True:
        unit = next((c[0] for c in clauses if len(c) == 1), None)
        if unit is None:
            break
        stats["forced"] += 1
        model += (unit,)
        clauses = simplify(clauses, unit)
        if clauses is None:
            return None
    if not clauses:
        return model
    stats["decisions"] += 1
    literal = clauses[0][0]
    for choice in (literal, -literal):
        rest = simplify(clauses, choice)
        if rest is not None:
            found = dpll(rest, stats, model + (choice,))
            if found is not None:
                return found
    return None


if __name__ == "__main__":
    FORMULA = [[1, 2], [-1, 3], [-2, -3], [2, 3]]
    for clauses in (FORMULA, [[1, 2], [-1, 2], [1, -2], [-1, -2]]):
        stats = {"decisions": 0, "forced": 0}
        print(dpll(clauses, stats), stats)
