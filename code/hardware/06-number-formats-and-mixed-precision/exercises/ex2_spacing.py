"""The gap between a number and the next one up, in float16 and bfloat16, at six magnitudes; and
the first integer n at which n + 1 rounds back to n."""
import torch

for dtype in (torch.float16, torch.bfloat16):
    gaps = []
    for x in (1.0, 2.0, 256.0, 2048.0, 4096.0, 32768.0):
        t = torch.tensor(x, dtype=dtype)
        gaps.append(f"{x:g}: {(torch.nextafter(t, t + 1e9) - t).item():g}")
    n = torch.tensor(1.0, dtype=dtype)
    while (n + 1) != n:
        n = n + 1
    print(f"{str(dtype):15s} gap at " + ", ".join(gaps))
    print(f"{'':15s} n + 1 == n from n = {n.item():g}")
