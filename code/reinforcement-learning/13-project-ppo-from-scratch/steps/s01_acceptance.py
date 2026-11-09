import numpy as np
from lab.rl_control import CartPole

SEEDS, EPISODES, BAR, NEEDED = range(10), 100, 475, 8  # written before any training run


def greedy_return(policy, seed, episodes=EPISODES):
    """Mean return of a policy over 100 episodes of CartPole (at most 500), starts drawn from seed."""
    env, total = CartPole(), 0.0
    for e in range(episodes):
        obs, over = env.reset(seed * 1000 + e), False
        while not over:
            obs, reward, terminated, truncated, _ = env.step(policy(obs))
            total, over = total + reward, terminated or truncated
    return total / episodes


def accept(returns):
    """The acceptance test: at least 8 of the 10 seeds reach a greedy return of 475."""
    return sum(r >= BAR for r in returns) >= NEEDED


rng = np.random.default_rng(0)
policies = {"always right": lambda obs: 1,
            "random": lambda obs: int(rng.integers(2)),
            "push towards the lean": lambda obs: int(obs[2] > 0),
            "and towards its fall": lambda obs: int(obs[2] + 0.5 * obs[3] > 0)}
print("the acceptance test on four hand-written policies, 10 seeds of 100 episodes")
for name, policy in policies.items():
    returns = [greedy_return(policy, seed) for seed in SEEDS]
    print(f"  {name:26s} {min(returns):6.1f} to {max(returns):6.1f}  passes: {accept(returns)}")
