import math

import numpy as np

tenth = np.float32(0.1)
x = np.full(10_000_000, tenth)
print("exact sum:     ", math.fsum(x.tolist()))
print("np.cumsum:     ", np.cumsum(x)[-1])
print("np.sum:        ", np.sum(x))
print("sum in float64:", np.sum(x, dtype=np.float64))

pieces = np.float32(0)
for i in range(0, len(x), 8192):
    pieces = pieces + np.sum(x[i : i + 8192])
print("pieces of 8192:", pieces)

for s in (100_000.0, 300_000.0, 600_000.0):
    s32 = np.float32(s)
    print(f"at {s:9.0f}: gap {np.spacing(s32)}, adding 0.1 adds {s32 + tenth - s32}")
