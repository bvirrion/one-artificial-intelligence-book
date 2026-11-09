"""Exercise 5: the twin critics of s05 with the mean of the two target critics in place of the minimum. Seed 0."""
import numpy as np
from _load import load
from lab.rl_control import MAX_TORQUE, Pendulum

old = "        return torch.min(self.critic_target(x2), self.critic2_target(x2))[:, 0]"
new = "        return (self.critic_target(x2) + self.critic2_target(x2))[:, 0] / 2"
names = load("s05_twin.py", [(old, new)])
history = names["train"](names["TD3"](3, 1, 0), Pendulum, MAX_TORQUE, 0, 20_000, probe=names["probe"])
for t, score, q, truth in history:
    print(f"  {t:6,d}  {score:7.1f}  {q:6.1f}  {truth:6.1f}  {q - truth:8.1f}")
print(f"mean of Q - true after 10,000 steps: {np.mean([q - truth for _, _, q, truth in history[5:]]):.1f}")
