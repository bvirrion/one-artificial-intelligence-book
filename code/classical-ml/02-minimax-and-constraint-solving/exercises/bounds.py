"""Exercise 8: what alpha-beta returns with a window, on random trees."""
import random


def tree(rng, b, d):
    return rng.randint(-50, 50) if d == 0 else [tree(rng, b, d - 1) for _ in range(b)]


def full(node):
    return node if isinstance(node, int) else max(-full(c) for c in node)


def alpha_beta(node, alpha, beta):
    if isinstance(node, int):
        return node
    best = -1000
    for child in node:
        value = -alpha_beta(child, -beta, -alpha)
        best = max(best, value)
        alpha = max(alpha, value)
        if alpha >= beta:
            break
    return best


def check(trials=2000, seed=0):
    rng = random.Random(seed)
    inside = above = below = 0
    for _ in range(trials):
        t = tree(rng, 3, 4)
        v = full(t)
        lo, hi = sorted(rng.sample(range(-60, 61), 2))
        r = alpha_beta(t, lo, hi)
        if lo < v < hi:
            assert r == v
            inside += 1
        elif v <= lo:
            assert v <= r <= lo
            below += 1
        else:
            assert hi <= r <= v
            above += 1
    return inside, below, above


if __name__ == "__main__":
    print("true value inside, at or below, at or above the window:", check())
