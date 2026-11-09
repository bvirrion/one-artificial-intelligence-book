import itertools


def brute(n, clauses):
    """Clauses are lists of integers: 3 means x3, -3 means not x3. Try every assignment."""
    tried = 0
    for values in itertools.product([False, True], repeat=n):
        tried += 1
        if all(any(values[abs(lit) - 1] == (lit > 0) for lit in clause) for clause in clauses):
            return values, tried
    return None, tried


FORMULA = [[1, 2], [-1, 3], [-2, -3], [2, 3]]
print(brute(3, FORMULA))
print(brute(2, [[1, 2], [-1, 2], [1, -2], [-1, -2]]))
