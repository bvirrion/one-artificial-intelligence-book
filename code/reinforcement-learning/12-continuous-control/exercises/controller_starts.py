"""Exercise 2: the hand-written swing-up controller of s01 on the 10 evaluation starts of s03 (seeds 1000 to 1009)."""
import numpy as np
from _load import load
from lab.rl_control import Pendulum

names = load("s01_swing_up.py")
returns = [names["episode"](names["controller"], Pendulum(), seed) for seed in range(1000, 1010)]
print("returns:", " ".join(f"{r:.1f}" for r in returns))
print(f"mean {np.mean(returns):.1f}")
