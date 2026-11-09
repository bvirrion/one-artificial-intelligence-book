import numpy as np
from lab.rl_control import CartPole


def score(policy, episodes=20, seed=1000):
    """Mean and worst return of a policy over separate episodes."""
    env, returns = CartPole(), []
    for i in range(episodes):
        s, total, over = env.reset(seed + i), 0.0, False
        while not over:
            s, r, terminated, truncated, _ = env.step(policy(s))
            total += r
            over = terminated or truncated
        returns.append(total)
    return float(np.mean(returns)), float(np.min(returns))


def by_hand(s):
    """Push towards where the pole is falling, and a little against the cart's drift."""
    return int(s[2] + 0.5 * s[3] + 0.02 * s[0] + 0.05 * s[1] > 0)


print("by hand: mean {:.1f}, worst {:.0f}".format(*score(by_hand)))
