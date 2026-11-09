import torch
from lab.rl_ppo import gae

# one environment, six steps; the episode terminates after step 2 and is cut by the time limit after step 5
rewards = torch.tensor([[1.0], [0.0], [2.0], [1.0], [1.0], [0.0]])
values = torch.tensor([[0.5], [1.0], [1.5], [0.2], [0.4], [0.6]])
next_values = torch.tensor([[1.0], [1.5], [9.0], [0.4], [0.6], [0.8]])  # V of the true next state
terminated = torch.tensor([[0], [0], [1], [0], [0], [0]])
ends = torch.tensor([[0], [0], [1], [0], [0], [1]])

for lam in (0.0, 0.5, 1.0):
    advantages, returns = gae(rewards, values, next_values, terminated, ends, gamma=0.9, lam=lam)
    print(f"lambda {lam}: advantages " + " ".join(f"{x:7.4f}" for x in advantages[:, 0].tolist()))

by_hand = 1.0 + 0.9 * 1.0 - 0.5 + 0.9 * 0.5 * (0.0 + 0.9 * 1.5 - 1.0) + (0.9 * 0.5) ** 2 * (2.0 - 1.5)
print(f"step 0 at lambda 0.5 by hand: {by_hand:.4f}")
