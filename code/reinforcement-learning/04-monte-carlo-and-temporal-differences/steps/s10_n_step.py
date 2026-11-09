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


def n_step(episodes, n, alpha):
    """Each state moves towards n rewards plus the value n steps on, if the episode lasts that long."""
    v = np.zeros(STATES)
    for states, rewards in episodes:
        length = len(rewards)
        for t in range(length):
            end = min(t + n, length)
            g = sum(rewards[t:end])
            if end < length:
                g += v[states[end]]
            v[states[t]] += alpha * (g - v[states[t]])
    return v


ALPHAS = (0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
print("    n " + "".join(f"{a:7.2f}" for a in ALPHAS) + "   (RMS after 10 episodes, 100 runs)")
for n in (1, 2, 4, 8, 16, 64):
    errors = []
    for alpha in ALPHAS:
        total = 0.0
        for seed in range(100):
            rng = np.random.default_rng(seed)
            total += rms(n_step([walk(rng) for _ in range(10)], n, alpha), TRUTH) / 100
        errors.append(total)
    print(f"{n:5d} " + "".join(f"{x:7.3f}" for x in errors))
