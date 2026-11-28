import numpy as np


def q_learning(env, n_states, episodes, alpha, gamma, eps, seed, cut_bootstrap=False):
    """Tabular Q-learning with eps-greedy behaviour. A time-limit truncation still
    bootstraps; only a real termination stops the target at r."""
    rng, Q = np.random.default_rng(seed), np.zeros((n_states, env.n_actions))
    for _ in range(episodes):
        s, end = env.reset(), False
        while not end:
            best = np.flatnonzero(Q[s] == Q[s].max())
            a = rng.integers(env.n_actions) if rng.random() < eps else rng.choice(best)
            s2, reward, terminated, truncated, _ = env.step(a)
            stop = terminated or (cut_bootstrap and truncated)  # the bug, when True
            target = reward + (0.0 if stop else gamma * Q[s2].max())
            Q[s, a] += alpha * (target - Q[s, a])
            s, end = s2, terminated or truncated
    return Q
