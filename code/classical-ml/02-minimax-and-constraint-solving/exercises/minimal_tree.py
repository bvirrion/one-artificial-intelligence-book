"""Weekend problem: the leaves alpha-beta reads, with perfect and with random order."""
import math
import random


def tree(rng, b, d):
    return rng.random() if d == 0 else [tree(rng, b, d - 1) for _ in range(b)]


def value(node):
    return node if isinstance(node, float) else max(-value(c) for c in node)


def perfect(node):
    """The same tree, with the best move first at every node."""
    if isinstance(node, float):
        return node
    return sorted((perfect(c) for c in node), key=value)


def leaves_read(node, alpha=-math.inf, beta=math.inf):
    if isinstance(node, float):
        return node, 1
    best, read = -math.inf, 0
    for child in node:
        v, n = leaves_read(child, -beta, -alpha)
        read += n
        best = max(best, -v)
        alpha = max(alpha, -v)
        if alpha >= beta:
            break
    return best, read


def minimal(b, d):
    return b ** math.ceil(d / 2) + b ** math.floor(d / 2) - 1


def table(trials=20, seed=0):
    rng = random.Random(seed)
    rows = []
    for b, d in ((2, 4), (2, 8), (2, 12), (3, 4), (3, 6), (3, 8), (4, 4), (4, 6), (5, 6)):
        best = rnd = 0
        for _ in range(trials):
            t = tree(rng, b, d)
            v, n = leaves_read(perfect(t))
            assert n == minimal(b, d) and abs(v - value(t)) < 1e-12
            best = n
            rnd += leaves_read(t)[1]
        rows.append((b, d, b**d, minimal(b, d), best, rnd / trials))
    return rows


def show():
    print("b  d   all leaves  formula  perfect  random order")
    for b, d, everything, formula, best, rnd in table():
        print(f"{b}  {d:2d} {everything:11d} {formula:8d} {best:8d} {rnd:13.1f}")
    rng = random.Random(1)
    print("effective branching factor, b = 4:")
    for d in (2, 4, 6, 8):
        rnd = sum(leaves_read(tree(rng, 4, d))[1] for _ in range(10)) / 10
        print(f"d = {d}: perfect {minimal(4, d) ** (1 / d):.2f}, random {rnd ** (1 / d):.2f}")


if __name__ == "__main__":
    show()
