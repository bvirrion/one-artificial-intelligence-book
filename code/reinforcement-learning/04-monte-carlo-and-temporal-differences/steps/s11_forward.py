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


print("alpha  lambda   RMS after 10 episodes, lambda-return computed forwards, 20 runs")
for alpha in (0.02, 0.05, 0.2):
    for lam in (0.0, 0.4, 0.8, 0.9, 1.0):
        total = 0.0
        for seed in range(20):
            rng = np.random.default_rng(seed)
            total += rms(forward([walk(rng) for _ in range(10)], lam, alpha), TRUTH) / 20
        print(f"{alpha:5.2f} {lam:6.1f} {total:8.3f}")
rng = np.random.default_rng(0)
visits = [max(states[:-1].count(s) for s in set(states[:-1])) for states, _ in (walk(rng) for _ in range(1000))]
print(f"visits to the most visited state in one episode: median {int(np.median(visits))}, highest {max(visits)}")
