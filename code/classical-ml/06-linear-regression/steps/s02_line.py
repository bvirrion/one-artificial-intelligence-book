import numpy as np
from s01_rentals import make_rentals

table = make_rentals()
temp, count = table["temp"], table["count"]
X = np.column_stack([np.ones_like(temp), temp])
w, *_ = np.linalg.lstsq(X, count, rcond=None)
print(f"count = {w[0]:.0f} + {w[1]:.0f} * temp")
