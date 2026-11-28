import numpy as np


def returns_to_go(rewards, ends, gamma):
    """G_t = r_t + gamma G_{t+1} within an episode, for a flat rollout of several
    episodes. ends[t] is True at the last step of an episode: the sum restarts there."""
    g, out = 0.0, np.zeros(len(rewards))
    for t in range(len(rewards) - 1, -1, -1):
        g = rewards[t] + gamma * g * (1.0 - ends[t])
        out[t] = g
    return out
