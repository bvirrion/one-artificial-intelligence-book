"""Exercise: three terms, three orders."""
import math

import numpy as np

print("given order:", np.sum(np.array([1e16, 1.0, -1e16])))
print("cancel first:", 1e16 - 1e16 + 1.0)
ordered = sorted([1e16, 1.0, -1e16], key=abs)
print("by size:", ordered, sum(ordered))
print("fsum:", math.fsum([1e16, 1.0, -1e16]))
print("0.1 + 0.7:", 0.1 + 0.7, "0.5 + 0.25:", 0.5 + 0.25)
