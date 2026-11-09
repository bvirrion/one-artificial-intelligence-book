"""Exercise 1: add a constant to every terrain's reward. Which constants leave the demonstrations optimal?"""
import numpy as np
from _load import load

ns = load("s02_trap.py")
phi = ns["features"](ns["make_map"](0))
starts = np.random.default_rng(0).choice(63, 20, replace=False)
demos = ns["demonstrate"](phi @ ns["TRUE_W"], starts)
for c in (-1.0, -0.1, 0.05, 0.1, 1.0):
    print(f"true w + {c:+.2f}: {ns['TRUE_W'] + c}: explains all 20: {ns['explains'](phi @ (ns['TRUE_W'] + c), demos)}")
