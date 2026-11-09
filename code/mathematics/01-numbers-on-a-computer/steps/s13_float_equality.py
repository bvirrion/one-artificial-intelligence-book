import numpy as np

x = 0.0
steps = 0
while x != 1.0 and steps < 100:
    x += 0.1
    steps += 1
    if steps in (9, 10, 11):
        print(f"step {steps}: x = {x!r}")
print(f"stopped after {steps} steps, at x = {x!r}")

x = 0.0
steps = 0
while x < 1.0:
    x += 0.1
    steps += 1
print(f"with x < 1.0: {steps} steps, x = {x!r}")

for i in range(10):
    x = (i + 1) / 10
print(f"counting integers: 10 steps, x = {x!r}")

print("isclose(0.1 + 0.2, 0.3):", np.isclose(0.1 + 0.2, 0.3))
print("isclose(1e-9, 2e-9):", np.isclose(1e-9, 2e-9))
print("isclose(1e-9, 2e-9, atol=0):", np.isclose(1e-9, 2e-9, atol=0))
