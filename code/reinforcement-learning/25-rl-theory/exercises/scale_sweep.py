"""Exercise 7: UCBVI's regret on the river as the bonus is scaled from the paper's down to nothing."""
from _load import load

ns = load("s07_bound.py")
P, R = ns["river"]()
for scale in (1.0, 0.1, 0.01, 0.001, 0.0001, 0.0):
    regret, smallest = ns["ucbvi"](P, R, 20, 10_000, scale=scale)
    print(f"bonus x {scale}: regret after 10,000 episodes {regret.sum():,.0f}; last 1,000 {regret[-1000:].sum():,.1f}; "
          f"smallest bonus {smallest:.4f}")
