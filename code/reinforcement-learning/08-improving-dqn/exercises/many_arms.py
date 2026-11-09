"""The chain of s02 and s03 with 2, 10 and 100 arms in B: how often does each method take left?"""
from common import functions

f = functions("s03_double_q.py", '\n\nprint("episode')
for arms in (2, 10, 100):
    f["ARMS"] = arms
    q_left, _ = f["q_learning"]()
    d_left, _ = f["double_q"]()
    print(f"{arms:3d} arms: left at episode 25: Q-learning {q_left[24]:.1%}, double {d_left[24]:.1%};"
          f" at 300: {q_left[299]:.1%}, {d_left[299]:.1%}")
