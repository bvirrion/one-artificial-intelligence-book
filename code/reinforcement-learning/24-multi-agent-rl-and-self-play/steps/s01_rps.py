import numpy as np

RPS = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], float)  # the row player's payoff; the column player gets minus it
NAMES = ("rock", "paper", "scissors")


def best_response(A, q):
    """The row player's best pure action against the column player's policy q, and what it earns."""
    values = A @ q
    return int(values.argmax()), values.max()


def exploitability(A, p, q):
    """What two best responders gain: the row player's best against q plus the column player's best against p. Zero
    exactly when (p, q) is an equilibrium of the zero-sum game A."""
    return (A @ q).max() - (p @ A).min()


for q in ([1 / 3, 1 / 3, 1 / 3], [0.4, 0.3, 0.3], [0.2, 0.3, 0.5]):
    a, v = best_response(RPS, np.array(q))
    print(f"against {np.round(q, 3)}: best response {NAMES[a]:8s} earns {v:+.3f}")
uniform = np.full(3, 1 / 3)
for p in (uniform, np.array([0.4, 0.3, 0.3]), np.array([1.0, 0.0, 0.0])):
    print(f"both play {np.round(p, 3)}: exploitability {exploitability(RPS, p, p):.3f}")
