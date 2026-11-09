import numpy as np

S, GAMMA = 20, 0.9


def chain(up=0.6):
    """Twenty states in a row: left always moves left; right moves right with probability up. Staying at the left end
    pays 0.1 a step, swimming right at the right end pays 1."""
    P, R = np.zeros((S, 2, S)), np.zeros((S, 2))
    for s in range(S):
        P[s, 0, max(s - 1, 0)] = 1.0
        P[s, 1, min(s + 1, S - 1)] += up
        P[s, 1, s] += 1 - up
    R[0, 0], R[S - 1, 1] = 0.1, 1.0
    return P, R


def fitted_q(P, R, N, features, seed, iterations=300):
    """Fitted Q-iteration from N sampled next states per state-action pair. features=None keeps a table; otherwise
    each action's targets are fitted by least squares on the features."""
    rng = np.random.default_rng(seed)
    nxt = np.array([[rng.choice(S, N, p=P[s, a]) for a in range(2)] for s in range(S)])
    q = np.zeros((S, 2))
    for _ in range(iterations):
        target = (R[..., None] + GAMMA * q.max(1)[nxt]).mean(-1)
        q = target if features is None else features @ np.linalg.lstsq(features, target, rcond=None)[0]
    return q


def policy_value(P, R, policy):
    states = np.arange(S)
    return np.linalg.solve(np.eye(S) - GAMMA * P[states, policy], R[states, policy])


P, R = chain()
q_star = np.zeros((S, 2))
for _ in range(2000):
    q_star = R + GAMMA * P @ q_star.max(1)
line = np.stack([np.ones(S), np.arange(S) / (S - 1)], 1)
best = line @ np.linalg.lstsq(line, q_star, rcond=None)[0]
print(f"Q* from {q_star.max(1).min():.3f} to {q_star.max(1).max():.3f}; the best straight line misses it by "
      f"{np.abs(best - q_star).max():.3f} at worst; N samples per pair, 20 seeds:")
for N in (1, 10, 100, 1000):
    row = []
    for features in (None, line):
        runs = [fitted_q(P, R, N, features, seed) for seed in range(20)]
        error = np.mean([np.abs(q - q_star).max() for q in runs])
        loss = round(float(np.mean([(q_star.max(1) - policy_value(P, R, q.argmax(1))).mean() for q in runs])), 6) + 0.0
        row.append(f"error {error:.3f}, policy loss {loss:.3f}")
    print(f"N = {N:4d}: table, {row[0]}; straight line, {row[1]}")
