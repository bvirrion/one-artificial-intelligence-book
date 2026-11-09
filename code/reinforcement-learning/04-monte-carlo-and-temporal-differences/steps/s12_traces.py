import numpy as np

STATES = 19  # stepping off the left pays -1, off the right +1


def walk(rng):
    """One episode as lists of states and rewards. states has one more entry; None marks the end."""
    s, states, rewards = STATES // 2, [STATES // 2], []
    while True:
        to = s + int(rng.choice((-1, 1)))
        if to < 0 or to >= STATES:
            states.append(None)
            rewards.append(float(2 * (to >= STATES) - 1))
            return states, rewards
        states.append(to)
        rewards.append(0.0)
        s = to


def rms(v, truth):
    return float(np.sqrt(((v - truth) ** 2).mean()))


TRUTH = np.arange(1, STATES + 1) / (STATES + 1) * 2 - 1


def forward(episodes, lam, alpha):
    """Offline: V is fixed during an episode, and each state moves towards its lambda-return."""
    v = np.zeros(STATES)
    for states, rewards in episodes:
        length = len(rewards)
        change = np.zeros(STATES)
        for t in range(length):
            g, weight = 0.0, 1.0 - lam
            partial = 0.0
            for k in range(1, length - t + 1):
                partial += rewards[t + k - 1]
                if t + k < length:
                    g += weight * (partial + v[states[t + k]])
                    weight *= lam
            g += lam ** (length - t - 1) * partial  # the whole return takes all the weight left
            change[states[t]] += alpha * (g - v[states[t]])
        v += change
    return v


def backward(episodes, lam, alpha):
    """Offline: each step's TD error is sent back to recent states, through a decaying trace."""
    v = np.zeros(STATES)
    for states, rewards in episodes:
        change, trace = np.zeros(STATES), np.zeros(STATES)
        for t, r in enumerate(rewards):
            to = states[t + 1]
            delta = r + (0.0 if to is None else v[to]) - v[states[t]]
            trace[states[t]] += 1.0
            change += alpha * delta * trace
            trace *= lam
        v += change
    return v


rng = np.random.default_rng(0)
episodes = [walk(rng) for _ in range(10)]
print("lambda   forward    backward   largest difference")
for lam in (0.0, 0.4, 0.8, 0.9, 1.0):
    f, b = forward(episodes, lam, 0.05), backward(episodes, lam, 0.05)
    assert np.abs(f - b).max() < 1e-10
    print(f"{lam:6.1f} {rms(f, TRUTH):8.3f} {rms(b, TRUTH):10.3f} {np.abs(f - b).max():14.1e}")
