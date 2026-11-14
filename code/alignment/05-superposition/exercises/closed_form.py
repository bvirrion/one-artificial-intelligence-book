"""Exercise 7: the three solutions for two features on a line, W = [1, 0], [0, 1] and
[1, -1], with b = 0: their exact expected losses, and the cheapest one on s09's grid."""
import torch

density = torch.tensor([1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01])
ratio = torch.logspace(-1, 1, 9)
print("density | extra importance " + " ".join(f"{v:5.2f}" for v in ratio))
for p in density.tolist():
    cells = []
    for r in ratio.tolist():
        drop_extra = r * p / 3  # feature 1 is lost whenever it is on: E[x^2] = 1/3
        drop_first = p / 3
        antipodal = p * p * (1 + r) / 6  # an error only when both are on: E[min^2] = 1/6
        losses = sorted([(antipodal, "  sup"), (drop_first, " only"), (drop_extra, "    -")])
        tie = losses[1][0] - losses[0][0] < 1e-9
        cells.append("  tie" if tie else losses[0][1])
    print(f"{p:7.2f} |                  " + " ".join(cells))
