"""n doors; the host, who knows, opens k goats that you did not pick; you switch to one of the others at random."""
import numpy as np


def formula(n, k):
    return (n - 1) / (n * (n - k - 1))


def simulate(n, k, games=50_000, seed=0):
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(games):
        car, pick = int(rng.integers(n)), int(rng.integers(n))
        goats = [d for d in range(n) if d != pick and d != car]
        opened = set(rng.choice(goats, size=k, replace=False).tolist())
        closed = [d for d in range(n) if d != pick and d not in opened]
        wins += closed[int(rng.integers(len(closed)))] == car
    return wins / games


if __name__ == "__main__":
    for n, k in ((3, 1), (4, 1), (10, 1), (10, 8)):
        won = simulate(n, k)
        print(f"{n} doors, {k} opened: switching {won:.4f}  formula {formula(n, k):.4f}  staying {1 / n:.4f}")
