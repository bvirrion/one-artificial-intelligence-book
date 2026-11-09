import signal

import numpy as np

GAMMA = 0.9


def on_alarm(signum, frame):
    raise TimeoutError("no episode has ended after 2 seconds")


def bounce(s):
    """Two rooms and a policy that goes back and forth, forever, earning 1 per step."""
    return 1 - s, 1.0


def monte_carlo():
    """Wait for the episode to end, then average the return."""
    s, rewards = 0, []
    while True:
        s, r = bounce(s)
        rewards.append(r)


def td(steps, alpha=0.1):
    """Update after each step. The episode never has to end."""
    v, s = np.zeros(2), 0
    for _ in range(steps):
        to, r = bounce(s)
        v[s] += alpha * (r + GAMMA * v[to] - v[s])
        s = to
    return v


signal.signal(signal.SIGALRM, on_alarm)
signal.alarm(2)
try:
    monte_carlo()
except TimeoutError as stopped:
    print("Monte Carlo:", stopped)
signal.alarm(0)
for steps in (10, 100, 1000):
    print(f"TD after {steps} steps of one endless episode: {np.round(td(steps), 3)}; truth {1 / (1 - GAMMA):.1f}")
