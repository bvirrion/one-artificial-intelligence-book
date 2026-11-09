import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s08_mutual import entropy_bits  # noqa: E402

joint = np.array([[0.20, 0.05, 0.05],
                  [0.05, 0.20, 0.05],
                  [0.05, 0.05, 0.30]])
x, y = joint.sum(axis=1), joint.sum(axis=0)
h_x, h_y, h_xy = entropy_bits(x), entropy_bits(y), entropy_bits(joint)
print(f"H(X) = {h_x:.4f}   H(Y) = {h_y:.4f}   H(X, Y) = {h_xy:.4f}")
print(f"H(Y | X) = {h_xy - h_x:.4f}   I(X; Y) = {h_x + h_y - h_xy:.4f} bits")
independent = np.outer(x, y)
print(f"with the product of the margins: I = {h_x + h_y - entropy_bits(independent):.1e}")
