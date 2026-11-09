import numpy as np

# The occasionally dishonest casino, with our numbers. State 0 is the fair die, state 1 the loaded one.
START = np.array([2 / 3, 1 / 3])
A = np.array([[0.95, 0.05],  # A[i, j] = P(next state j | state i)
              [0.10, 0.90]])
B = np.array([[1 / 6] * 6,  # B[i, k] = P(face k + 1 | state i)
              [0.1] * 5 + [0.5]])


def sample(T, seed=0):
    """Generated rolls: walk the states with A, draw each face from the current state's row of B."""
    rng = np.random.default_rng(seed)
    z = np.empty(T, dtype=int)
    z[0] = rng.choice(2, p=START)
    for t in range(1, T):
        z[t] = rng.choice(2, p=A[z[t - 1]])
    x = np.array([rng.choice(6, p=B[s]) for s in z])
    return x, z


if __name__ == "__main__":
    x, z = sample(2000)
    print("rolls :", "".join(str(f + 1) for f in x[:60]))
    print("states:", "".join("FL"[s] for s in z[:60]))
    print(f"2000 rolls: {z.mean():.3f} of them loaded; sixes {np.mean(x == 5):.3f} overall,"
          f" {np.mean(x[z == 1] == 5):.3f} on the loaded die")
