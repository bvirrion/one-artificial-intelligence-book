"""Exercise 5: the uniform random policy, by a linear solve and by rollouts."""
import numpy as np
from common import functions

f = functions()
P, r = f["arrays"](0.1)
n = 25
gamma = 0.99
P_pi, r_pi = P.mean(axis=1), r.mean(axis=1)
v = np.linalg.solve(np.eye(n) - gamma * P_pi, r_pi)
env = f["Grid"](0.1)
env.reset(5)
rng = np.random.default_rng(6)
returns = []
for _ in range(10_000):
    trajectory = f["episode"](env, lambda s: int(rng.integers(4)))
    returns.append(f["discounted_return"]([x[2] for x in trajectory], gamma))
mean, se = np.mean(returns), np.std(returns) / 10_000**0.5
start = v[f["START"]]
print(f"solve {start:.3f}, rollouts {mean:.3f}, difference {abs(start - mean) / se:.2f} standard errors")
