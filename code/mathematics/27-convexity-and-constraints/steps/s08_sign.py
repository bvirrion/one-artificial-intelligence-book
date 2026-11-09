"""The same search with the multipliers' sign flipped."""
import numpy as np
from s07_kkt import NAMES, f, kkt

for active, v, mu in kkt(sign=-1.0):
    print(f"active {[NAMES[i] for i in active]}: point {np.round(v, 4)}, mu {np.round(mu, 4)}, f = {f(v):.4f}")
