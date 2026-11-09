"""The share of 100 runs that end on an optimal joint action of the penalty game, against the penalty k, for two
independent learners and for one table over joint actions."""
from common import load, write_rows

ns = load("s11_joint")
rows = []
for k in range(0, -101, -10):
    R = ns["penalty_game"](k)
    best, middle, _ = ns["outcomes"](*ns["independent"](R))
    a, b = ns["joint"](R)
    rows.append([k, best, middle, int(((a == b) & (a != 1)).sum())])
    print(rows[-1])
write_rows("coordination.csv", ["k", "independent_optimal", "independent_middle", "joint_optimal"], rows)
