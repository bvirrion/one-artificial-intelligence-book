import itertools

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



def forward(x):
    """alpha[t, j] = P(x_1..x_t, z_t = j). Each step: the previous row times A, times the emission."""
    alpha = np.empty((len(x), len(START)))
    alpha[0] = START * B[:, x[0]]
    for t in range(1, len(x)):
        alpha[t] = (alpha[t - 1] @ A) * B[:, x[t]]
    return alpha


def by_enumeration(x):
    """P(x): the sum over all 2^T state paths of the path's joint probability."""
    total = 0.0
    for z in itertools.product((0, 1), repeat=len(x)):
        p = START[z[0]] * B[z[0], x[0]]
        for t in range(1, len(x)):
            p *= A[z[t - 1], z[t]] * B[z[t], x[t]]
        total += p
    return total



def forward_scaled(x):
    """The same recursion, each row divided by its sum c_t; log P(x) = sum of log c_t."""
    alpha, c = np.empty((len(x), len(START))), np.empty(len(x))
    a = START * B[:, x[0]]
    for t in range(len(x)):
        if t:
            a = (alpha[t - 1] @ A) * B[:, x[t]]
        c[t] = a.sum()
        alpha[t] = a / c[t]  # P(z_t | x_1..x_t): the filtered posterior
    return alpha, c



def posterior(x):
    """Forward-backward: beta[t] = P(x_{t+1}..x_T | z_t) / scale, and P(z_t | all rolls) = alpha * beta."""
    alpha, c = forward_scaled(x)
    beta = np.ones((len(x), len(START)))
    for t in range(len(x) - 2, -1, -1):
        beta[t] = A @ (B[:, x[t + 1]] * beta[t + 1]) / c[t + 1]
    return alpha * beta, alpha, beta, c



def viterbi(x):
    """The single most probable path: keep, for each state, the best log-probability of a path ending there."""
    logA, logB = np.log(A), np.log(B)
    score = np.log(START) + logB[:, x[0]]
    back = np.zeros((len(x), len(START)), dtype=int)
    for t in range(1, len(x)):
        cand = score[:, None] + logA  # cand[i, j]: best path to i, then a step to j
        back[t] = cand.argmax(0)
        score = cand.max(0) + logB[:, x[t]]
    path = [int(score.argmax())]
    for t in range(len(x) - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return np.array(path[::-1]), float(score.max())



def switches(states):
    return int(np.sum(states[1:] != states[:-1]))


if __name__ == "__main__":
    x, z = sample(2000)
    print("rolls :", "".join(str(f + 1) for f in x[:60]))
    print("states:", "".join("FL"[s] for s in z[:60]))
    print(f"2000 rolls: {z.mean():.3f} of them loaded; sixes {np.mean(x == 5):.3f} overall,"
          f" {np.mean(x[z == 1] == 5):.3f} on the loaded die")
    short = x[:12]
    print(f"first 12 rolls: forward {forward(short)[-1].sum():.6e}, all 4096 paths {by_enumeration(short):.6e}")
    with np.errstate(invalid="ignore"):
        raw = forward(x)
        filtered = raw[-1] / raw[-1].sum()
    last = np.flatnonzero(raw.sum(1) > 0)[-1] + 1
    print(f"2000 rolls, raw: P(x) = {raw[-1].sum()}; P(loaded at roll 2000 | rolls) = {filtered[1]};"
          f" the last nonzero row is roll {last}")
    alpha, c = forward_scaled(x)
    print(f"2000 rolls, scaled: log P(x) = {np.log(c).sum():.2f}; P(loaded at roll 2000 | rolls) = {alpha[-1, 1]:.3f}")
    gamma = posterior(x)[0]
    print(f"rows of P(z_t | all rolls) sum to 1 within {np.abs(gamma.sum(1) - 1).max():.1e}")
    print(f"most probable state at each roll: right for {np.mean(gamma.argmax(1) == z):.3f} of rolls;"
          f" filtering alone: {np.mean(alpha.argmax(1) == z):.3f}")
    path, best = viterbi(x)
    print(f"Viterbi path: right for {np.mean(path == z):.3f} of rolls; log P(path, rolls) = {best:.2f}")
    print(f"switches: true {switches(z)}, Viterbi {switches(path)},"
          f" most probable state per roll {switches(gamma.argmax(1))}")
