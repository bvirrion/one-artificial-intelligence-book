"""Exercise 2: how much of the source's running statistics survives k training-mode batches."""
import math

momentum = 0.1  # PyTorch's default: new = (1 - momentum) old + momentum batch
for k in (1, 7, 32, 320):
    print(f"after {k:3d} batches the source's share is {(1 - momentum) ** k:.3g}")
print(f"half gone after {math.log(0.5) / math.log(1 - momentum):.2f} batches")
