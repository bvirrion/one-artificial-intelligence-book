"""Exact values for Catch, by backward induction over every state."""
import itertools

GAMMA = 0.99
ROWS, COLS = 10, 5


def next_paddle(paddle, a):
    return min(max(paddle + a - 1, 0), COLS - 1)


def solve(backup):
    """V[(height, ball, paddle)]: height runs from 0 to ROWS - 1, where the episode has ended."""
    v = {}
    for height in range(ROWS - 2, -1, -1):
        for ball, paddle in itertools.product(range(COLS), range(COLS)):
            values = []
            for a in range(3):
                to = next_paddle(paddle, a)
                if height + 1 == ROWS - 1:
                    values.append(1.0 if to == ball else -1.0)
                else:
                    values.append(GAMMA * v[height + 1, ball, to])
            v[height, ball, paddle] = backup(values)
    return v


best = solve(max)
rand = solve(lambda values: sum(values) / 3)
start = COLS // 2
print("optimal, by ball column:", " ".join(f"{best[0, b, start]:.4f}" for b in range(COLS)))
print("random,  by ball column:", " ".join(f"{rand[0, b, start]:.4f}" for b in range(COLS)))
print(f"mean over the column: optimal {sum(best[0, b, start] for b in range(COLS)) / COLS:.4f},"
      f" random {sum(rand[0, b, start] for b in range(COLS)) / COLS:.4f}")
