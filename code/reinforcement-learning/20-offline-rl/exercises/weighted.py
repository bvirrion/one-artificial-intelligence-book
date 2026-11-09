"""Exercise 7: weighted per-decision importance sampling (each step's weights divided by their mean over the batch)
against the plain per-decision estimate: mean and spread over 200 batches of 100 episodes, by horizon."""
import numpy as np
from _load import load

ns = load("s09_importance.py")
env = ns["grid"]()
pi, beta = ns["soft_greedy"](ns["exact_q"](env)), ns["logger_probs"](env.n_states, 0.3)
log, _ = ns["collect"](env, ns["logger"](0.3), 20_000, 1)
episodes, current = [], []
for s, a, r, _, done in log:
    current.append((s, a, r))
    if done or len(current) == 50:
        episodes, current = episodes + [current], []


def weights(batch, horizon):
    """Per-step products of ratios and discounted rewards. After an episode ends its product stays as it was and
    its rewards are 0, as if it sat in the goal."""
    w, g = np.zeros((len(batch), horizon)), np.zeros((len(batch), horizon))
    for i, steps in enumerate(batch):
        ratio = 1.0
        for t in range(horizon):
            if t < len(steps):
                s, a, r = steps[t]
                ratio *= pi[s, a] / beta[s, a]
                g[i, t] = ns["GAMMA"] ** t * r
            w[i, t] = ratio
    return w, g


for horizon in (4, 8, 16):
    plain, weighted = [], []
    for b in range(200):
        w, g = weights(episodes[100 * b:100 * b + 100], horizon)
        plain.append((w * g).sum(1).mean())
        weighted.append(((w * g).mean(0) / w.mean(0)).sum())
    true = ns["truncated_value"](env, pi, horizon)
    print(f"horizon {horizon:2d}: true {true:6.2f}; per-decision {np.mean(plain):6.2f} +- {np.std(plain):4.2f}; "
          f"weighted {np.mean(weighted):6.2f} +- {np.std(weighted):4.2f}")
