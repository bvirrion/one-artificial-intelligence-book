import torch

big = torch.tensor(1e8)
print("float32: 1e8 + 1 - 1e8 =", (big + 1 - big).item())
print("float64: 1e8 + 1 - 1e8 =", (big.double() + 1 - big.double()).item())

n = 2**24
print("largest exact run of integers in float32 ends at", n)
print("  ", n, "+ 1 =", int(torch.tensor(float(n)) + 1))

for dtype in (torch.float32, torch.float64):
    total = torch.tensor(0.0, dtype=dtype)
    step = torch.tensor(0.1, dtype=dtype)
    for _ in range(1_000_000):
        total += step
    print(f"{dtype}: 0.1 added a million times = {total.item():.6f}")
