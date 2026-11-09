import math

import numpy as np

print("largest int64:", np.iinfo(np.int64).max)
for n in (20, 21, 25):
    wrapped = np.prod(np.arange(1, n + 1))
    print(f"{n}! by np.prod: {wrapped}")
    print(f"{n}! in Python: {math.factorial(n)}")
print("25! in float64:", np.prod(np.arange(1.0, 26.0)))
