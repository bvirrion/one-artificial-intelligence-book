"""Weekend problem: the fixed cost of a call. x + y at 1 to 1,000,000 elements under three
modes, in 5 interleaved rounds; t = a + b n fitted in each round (weights 1/t); for each
mode, the median a and the size from which a is under 10 % of a call, with the range of
the 5 rounds. Laptop."""
import common  # noqa: F401
import numpy as np
import torch
from calls import loops
from lab.timing import interleave

sizes = [10**p for p in range(7)]
modes = {"autograd on": torch.enable_grad, "no_grad": torch.no_grad,
         "inference_mode": torch.inference_mode}


def loop(context, n):
    k = loops(n)
    with torch.inference_mode() if context is torch.inference_mode else torch.no_grad():
        x = torch.ones(n)
    w = torch.ones(n, requires_grad=context is not torch.inference_mode)

    def run():
        with context():
            for _ in range(k):
                x + w
    return run, k


fits = {m: [] for m in modes}
for _ in range(5):
    for mode, context in modes.items():
        times = []
        for n in sizes:
            run, k = loop(context, n)
            times.append(interleave({"one": run}, rounds=3, repeat=3)["one"].median / k)
        b, a = np.polyfit(sizes, times, 1, w=1 / np.array(times))
        fits[mode].append((a, 9 * a / b))
for mode, rounds in fits.items():
    a, n10 = np.array(rounds).T
    print(f"{mode:15s} a {1e6 * np.median(a):5.2f} us [{1e6 * a.min():.2f}, {1e6 * a.max():.2f}]; "
          f"a < 10 % from {np.median(n10):9,.0f} elements [{n10.min():,.0f}, {n10.max():,.0f}]")
