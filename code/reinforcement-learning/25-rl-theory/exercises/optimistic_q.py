"""Exercise 5: epsilon-greedy Q-learning on the river with every Q started at H instead of 0."""
from _load import load

START = ("    Q, v_star = np.zeros((H + 1, S, 2)), ", "    Q, v_star = np.full((H + 1, S, 2), float(H)), ")
LAST = ("    regret, far = np.zeros(episodes), 0\n", "    regret, far = np.zeros(episodes), 0\n    Q[H] = 0.0\n")
ns = load("s05_river.py", [START, LAST])
P, R = ns["river"]()
for seed in range(3):
    regret, far = ns["q_learning"](P, R, 20, 10_000, seed=seed)
    print(f"seed {seed}: regret after 10,000 episodes {regret.sum():,.0f}; last 1,000 {regret[-1000:].sum():.1f}; "
          f"steps at the right bank {far:,}")
