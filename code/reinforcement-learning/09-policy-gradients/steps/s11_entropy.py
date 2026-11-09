import numpy as np

RUNS, ARMS, PULLS, LR = 400, 10, 2000, 0.5
MEANS = np.linspace(0.0, 0.9, ARMS)  # arm 9 is best, by 0.1


def run(bonus, seed=0):
    """RUNS softmax bandits at once, one pull per update, a running-mean baseline, and an entropy bonus."""
    rng = np.random.default_rng(seed)
    theta, baseline = np.zeros((RUNS, ARMS)), np.zeros(RUNS)
    rows = np.arange(RUNS)
    for _ in range(PULLS):
        pi = np.exp(theta - theta.max(axis=1, keepdims=True))
        pi /= pi.sum(axis=1, keepdims=True)
        a = (pi.cumsum(axis=1) > rng.random(RUNS)[:, None]).argmax(axis=1)
        r = rng.normal(MEANS[a], 1.0)
        score = -pi
        score[rows, a] += 1.0
        entropy = -(pi * np.log(pi + 1e-12)).sum(axis=1)
        entropy_grad = -pi * (np.log(pi + 1e-12) + entropy[:, None])
        theta += LR * ((r - baseline)[:, None] * score + bonus * entropy_grad)
        baseline += 0.05 * (r - baseline)
    return pi, entropy


print(f"{RUNS} runs, {ARMS} arms, {PULLS} pulls; arm means 0 to 0.9, noise 1")
print("bonus   on the best arm   best arm's probability (median)   entropy (median)   expected reward")
for bonus in (0.0, 0.01, 0.05, 0.2):
    pi, entropy = run(bonus)
    print(f"{bonus:5.2f}  {np.mean(pi.argmax(axis=1) == ARMS - 1):16.0%}  {np.median(pi[:, -1]):32.3f}"
          f"  {np.median(entropy):17.3f}  {(pi @ MEANS).mean():15.3f}")
