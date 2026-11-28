import numpy as np


def viterbi(log_start, log_trans, log_emit, obs):
    """Most probable hidden sequence of an HMM, in log space: best[t, s] is the
    best log-probability of a path ending in state s at time t, and back[t, s]
    the state before it. O(T S^2)."""
    T, S = len(obs), len(log_start)
    best = np.empty((T, S))
    back = np.zeros((T, S), dtype=int)
    best[0] = log_start + log_emit[:, obs[0]]
    for t in range(1, T):
        scores = best[t - 1][:, None] + log_trans  # [from, to]
        back[t] = scores.argmax(axis=0)
        best[t] = scores.max(axis=0) + log_emit[:, obs[t]]
    path = [int(best[-1].argmax())]
    for t in range(T - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return path[::-1], float(best[-1].max())
