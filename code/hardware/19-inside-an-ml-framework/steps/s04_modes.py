"""A benchmark of x + y on 100 elements taken with autograd on, used to plan a server that
runs under inference_mode. The three modes timed, interleaved, on the laptop."""
import torch
from calls import per_call_interleaved

n = 100
x, w = torch.ones(n), torch.ones(n, requires_grad=True)
with torch.inference_mode():
    xi, yi = torch.ones(n), torch.ones(n)


K = 1000


def loop(context, a, b):
    """K adds of a and b, all under one context."""
    def run():
        with context():
            for _ in range(K):
                a + b
    return run


t = per_call_interleaved({"autograd on": loop(torch.enable_grad, x, w),
                          "no_grad": loop(torch.no_grad, x, w),
                          "inference_mode": loop(torch.inference_mode, xi, yi)}, k=K)
for mode, s in t.items():
    print(f"{mode:15s} {1e6 * s:6.2f} us per add")
bench, real = t["autograd on"], t["inference_mode"]
print(f"benchmark (autograd on): 10,000 adds per request take {1e3 * 1e4 * bench:.1f} ms")
print(f"the server (inference_mode) takes {1e3 * 1e4 * real:.1f} ms: "
      f"the benchmark is {bench / real:.2f} times too slow")
