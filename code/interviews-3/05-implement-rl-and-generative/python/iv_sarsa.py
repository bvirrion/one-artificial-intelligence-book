import numpy as np


def td_control(env, episodes, alpha, gamma, eps, seed, method):
    """SARSA ("sarsa") or Q-learning ("q") with the same eps-greedy behaviour."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))

    def act(s):
        if rng.random() < eps:
            return int(rng.integers(env.n_actions))
        return int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))

    for _ in range(episodes):
        s, end = env.reset(), False
        a = act(s)
        while not end:
            s2, reward, terminated, truncated, _ = env.step(a)
            a2 = act(s2)
            nxt = Q[s2, a2] if method == "sarsa" else Q[s2].max()
            target = reward + (0.0 if terminated else gamma * nxt)
            Q[s, a] += alpha * (target - Q[s, a])
            s, a, end = s2, a2, terminated or truncated
    return Q
