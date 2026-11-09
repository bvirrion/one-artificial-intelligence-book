import numpy as np

n = np.float32(16_777_212)
target = 16_777_220
budget = 20
steps = 0
while n < target and steps < budget:
    before = n
    n = n + 1
    steps += 1
    if steps <= 6:
        print(f"step {steps}: {before:.0f} + 1 = {n:.0f}")
print(f"stopped by the budget after {steps} steps, at {n:.0f}")
print("2 ** 24 =", 2**24)
