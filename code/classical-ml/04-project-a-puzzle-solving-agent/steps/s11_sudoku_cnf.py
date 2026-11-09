from itertools import combinations

from s10_sudoku import UNITS, make_puzzle, valid


def var(r, c, d):
    """Cell (r, c) holds digit d: 729 variables, numbered from 1."""
    return 81 * r + 9 * c + d


def encode(clues):
    clauses = [[var(*cell, digit)] for cell, digit in clues.items()]
    for r in range(9):
        for c in range(9):
            clauses.append([var(r, c, d) for d in range(1, 10)])
            clauses += [[-var(r, c, a), -var(r, c, b)] for a, b in combinations(range(1, 10), 2)]
    for unit in UNITS:
        for d in range(1, 10):
            clauses.append([var(*cell, d) for cell in unit])
            clauses += [[-var(*a, d), -var(*b, d)] for a, b in combinations(unit, 2)]
    return clauses


def propagate(clauses, assignment, stats):
    """Watch nothing, scan everything: slow, and enough for 729 variables."""
    while True:
        unit = next((c[0] for c in clauses if len(c) == 1), None)
        if unit is None:
            return clauses
        stats["forced"] += 1
        assignment.append(unit)
        out = []
        for clause in clauses:
            if unit in clause:
                continue
            if -unit in clause:
                clause = [lit for lit in clause if lit != -unit]
                if not clause:
                    return None
            out.append(clause)
        clauses = out


def dpll(clauses, stats, assignment=()):
    assignment = list(assignment)
    clauses = propagate(clauses, assignment, stats)
    if clauses is None:
        return None
    if not clauses:
        return assignment
    stats["decisions"] += 1
    literal = min(clauses, key=len)[0]
    for choice in (literal, -literal):
        found = dpll(clauses + [[choice]], stats, assignment)
        if found is not None:
            return found
    return None


def decode(assignment):
    return {((v - 1) // 81, (v - 1) % 81 // 9): (v - 1) % 9 + 1 for v in assignment if v > 0}


if __name__ == "__main__":
    print("seed  clauses  decisions  forced  valid")
    for seed in range(3):
        clues, _ = make_puzzle(seed, 24)
        clauses = encode(clues)
        stats = {"decisions": 0, "forced": 0}
        model = dpll(clauses, stats)
        ok = valid(decode(model), clues)
        print(f"{seed:4d} {len(clauses):8d} {stats['decisions']:10d} {stats['forced']:7d} {ok}")
