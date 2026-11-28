import torch


def gae(rewards, values, next_values, terminated, truncated, gamma, lam):
    """GAE for (T, N) rollouts of N environments that reset on their own.

    next_values[t] = V(s_{t+1}); where truncated[t], s_{t+1} is the final state
    before the reset, not the new episode's first state."""
    boot = 1.0 - terminated.float()  # a time limit still bootstraps
    trace = 1.0 - (terminated | truncated).float()  # either end cuts the trace
    delta = rewards + gamma * boot * next_values - values
    adv = torch.zeros_like(delta)
    running = torch.zeros_like(delta[0])
    for t in range(len(delta) - 1, -1, -1):
        running = delta[t] + gamma * lam * trace[t] * running
        adv[t] = running
    return adv, adv + values
