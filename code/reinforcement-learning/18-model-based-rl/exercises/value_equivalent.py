"""Exercise 8: a model that predicts the wrong next state most of the time, and plans exactly as well as the true one.
A corridor of 7 cells, actions left and right, a reward on entering either end; the wrong model sends each move to
the mirror image of its true next cell."""
import numpy as np

CELLS, GAMMA = 7, 0.9


def true_model(s, a, ends=(1.0, 1.0)):
    nxt = min(max(s + (1 if a else -1), 0), CELLS - 1)
    reward = ends[0] if nxt == 0 and s != 0 else ends[1] if nxt == CELLS - 1 and s != CELLS - 1 else 0.0
    return nxt, reward


def mirrored(s, a, ends=(1.0, 1.0)):
    nxt, reward = true_model(s, a, ends)
    return CELLS - 1 - nxt, reward


def plan(model, ends, sweeps=200):
    """Value iteration with the model's next states; the end cells are terminal. Returns Q (cells, 2)."""
    v = np.zeros(CELLS)
    for _ in range(sweeps):
        q = np.array([[r + GAMMA * v[n] * (n not in (0, CELLS - 1)) for n, r in (model(s, a, ends) for a in (0, 1))]
                      for s in range(CELLS)])
        v = q.max(1)
        v[[0, CELLS - 1]] = 0.0
    return q


inner = range(1, CELLS - 1)
right = np.mean([mirrored(s, a)[0] == true_model(s, a)[0] for s in inner for a in (0, 1)])
print(f"the mirrored model predicts the right next cell on {right:.0%} of the {2 * len(inner)} moves from inner cells")
for ends in ((1.0, 1.0), (1.0, 0.5)):
    q_true, q_wrong = plan(true_model, ends), plan(mirrored, ends)
    print(f"rewards {ends}: true Q of the inner cells {np.round(q_true[1:-1].max(1), 3)}; mirrored "
          f"{np.round(q_wrong[1:-1].max(1), 3)}; greedy moves {q_true[1:-1].argmax(1)} against "
          f"{q_wrong[1:-1].argmax(1)}")
