import numpy as np


def nstep_targets(rewards, boot, terminated, truncated, gamma, n):
    """n-step targets for a flat rollout: up to n rewards, then gamma^m boot[j],
    where boot[j] is the bootstrap value of s_{j+1} (max_a Q_target, say).
    A termination stops the sum with no bootstrap; a truncation or the end of the
    rollout stops it early and bootstraps from the state reached."""
    T, y = len(rewards), np.zeros(len(rewards))
    for t in range(T):
        g, disc = 0.0, 1.0
        for j in range(t, min(t + n, T)):
            g, disc = g + disc * rewards[j], disc * gamma
            if terminated[j]:
                break
            if truncated[j] or j == min(t + n, T) - 1:
                g += disc * boot[j]
                break
        y[t] = g
    return y
