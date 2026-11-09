"""Exercise: a nonzero potential at the end adds gamma^T * phi(end) to each ending."""
import numpy as np
from common import functions
from lab.rl_envs import GridWorld

g = functions("s10_shaping.py", '\n\nGOALS = {"cliff"')
solve, Shaped, gap = g["solve"], g["Shaped"], g["gap"]
GAMMA = 0.9
env = GridWorld(1, 6, rewards={(0, 0): 0.3, (0, 5): 1.0}, start=(0, 2), limit=50)


def bonus(end):
    def phi(s):
        return end[s] if s in env.rewards else 0.0

    return lambda s, to: GAMMA * phi(to) - phi(s)


print("end value left, right   V at start under the shaped task   gap")
for left, right in ((0.0, 0.0), (5.0, 5.0), (-5.0, -5.0), (2.0, 0.0)):
    q = solve(Shaped(env, bonus({0: left, 5: right})), GAMMA)[0]
    print(f"{left:5.1f} {right:5.1f}  {q[env.start].max():8.4f}  {gap(env, q, GAMMA):.4f}")
base = solve(env, GAMMA)[0]
print("V* at start, plain:", round(float(base[env.start].max()), 4))
print("action values:", np.round(base[env.start], 4).tolist())
