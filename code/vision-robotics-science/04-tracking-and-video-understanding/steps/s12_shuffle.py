"""The counterfactual test: shuffle the order of each clip's frames. A model that keeps its
accuracy did not use the order, and so did not use the motion."""
import numpy as np
from actions import accuracy, make_actions, trained

x, y, _ = make_actions(500, seed=3, shortcut=0.5)
for net in ("frame", "diff", "3d"):
    model = trained(net)
    shuffled = [accuracy(model, x, y, shuffle=True, seed=s) for s in range(5)]
    print(f"{net:>5}: in order {accuracy(model, x, y):.3f}; frames shuffled, five orders:"
          f" {np.round(shuffled, 3).tolist()}")
