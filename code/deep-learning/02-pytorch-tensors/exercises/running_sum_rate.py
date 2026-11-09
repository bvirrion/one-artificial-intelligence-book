"""Exercise 5: the step that adding 0.1 really takes, in each binade of float32."""
import numpy as np

step = np.float32(0.1)
print(f"0.1 in float32 is {float(step):.12f}")
for low in (2**12, 2**13, 2**14, 2**15, 2**16):
    total = np.float32(low)
    real = float(np.float32(total + step)) - float(total)
    print(f"from {low:6d}: spacing {float(np.spacing(total)):.7f}  each add moves by {real:.7f}")
total = np.cumsum(np.full(1_000_000, 0.1, dtype=np.float32), dtype=np.float32)
print("after a million adds", float(total[-1]))
