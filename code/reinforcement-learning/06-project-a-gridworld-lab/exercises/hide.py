"""Exercise: how the discount decides whether an exploring learner ever arrives."""
from common import functions
from lab.rl_envs import CliffWalk

g = functions("s06_acceptance.py", '\n\nMETHODS = ("mc"')
train, gap = g["train"], g["gap"]
env = CliffWalk(limit=200)
print("gamma  loop value  V*       SARSA arrives  Q-learning arrives  (of 20)")
for gamma in (0.8, 0.9, 0.95, 0.99):
    best = g["solve"](env, gamma)[0][env.start].max()
    loop = -1 / (1 - gamma)
    counts = []
    for method in ("sarsa", "q"):
        gaps = [gap(env, train(env, method, seed, gamma)[0], gamma) for seed in range(20)]
        counts.append(sum(x < best - loop - 1e-6 for x in gaps))
    print(f"{gamma:4.2f}  {loop:10.2f}  {best:7.3f}  {counts[0]:13d}  {counts[1]:18d}")
