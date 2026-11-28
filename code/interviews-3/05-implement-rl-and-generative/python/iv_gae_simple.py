import numpy as np


def gae(rewards, values, last_value, terminated, gamma, lam):
    """Advantages for one rollout of one environment.

    values[t] = V(s_t); last_value = V of the state after the last step;
    terminated[t] means s_{t+1} is terminal: no bootstrap, and the trace restarts."""
    T = len(rewards)
    nxt = np.append(values[1:], last_value)
    keep = 1.0 - np.asarray(terminated, float)
    delta = rewards + gamma * keep * nxt - values
    adv, running = np.zeros(T), 0.0
    for t in range(T - 1, -1, -1):
        running = delta[t] + gamma * lam * keep[t] * running
        adv[t] = running
    return adv, adv + values  # advantages and the critic's targets
