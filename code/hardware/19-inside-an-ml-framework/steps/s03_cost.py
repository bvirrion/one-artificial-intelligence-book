"""The time of one x + y against the number of elements, 1 to 10 million, with autograd on
(one input requires grad), under no_grad and under inference_mode, each fitted by
t = a + b n (weights 1/t): a is what every call pays, b the time per element. Laptop."""
import numpy as np
import torch
from calls import loops, per_call

sizes = [10**p for p in range(8)]
modes = {"autograd on": torch.enable_grad, "no_grad": torch.no_grad,
         "inference_mode": torch.inference_mode}
times = {m: [] for m in modes}
for n in sizes:
    with torch.inference_mode():
        xi, yi = torch.ones(n), torch.ones(n)
    x, w = torch.ones(n), torch.ones(n, requires_grad=True)
    for mode, context in modes.items():
        a, b = (xi, yi) if mode == "inference_mode" else (x, w)
        with context():
            times[mode].append(per_call(lambda a=a, b=b: a + b, loops(n)))
print(f"{'elements':>10s} " + " ".join(f"{m:>15s}" for m in modes) + "   (us per call)")
for i, n in enumerate(sizes):
    print(f"{n:10,d} " + " ".join(f"{1e6 * times[m][i]:15.2f}" for m in modes))
for mode, t in times.items():
    b, a = np.polyfit(sizes, t, 1, w=1 / np.array(t))
    print(f"{mode:15s} a = {1e6 * a:5.2f} us, b = {1e9 * b:.3f} ns per element; "
          f"a < 10 % of a call from {9 * a / b:,.0f} elements")
