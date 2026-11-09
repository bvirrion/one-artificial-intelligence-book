"""Exercise: a running total of a constant loss of 2.0 in float32."""
import numpy as np

totals = np.cumsum(np.full(20_000_000, np.float32(2.0)))
stuck = np.nonzero(totals[1:] == totals[:-1])[0][0] + 2
print("first step that changes nothing:", stuck)
print("the total there:", totals[stuck - 1], "and at the end:", totals[-1])
print("mean reported after 1e8 steps:", float(totals[-1]) / 1e8)
