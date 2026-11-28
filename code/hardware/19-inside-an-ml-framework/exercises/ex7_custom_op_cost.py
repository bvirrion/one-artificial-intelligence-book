"""s06's custom operator, whose kernel is NumPy, against the same computation in torch
operators, on 8 and on 1,000,000 elements. Laptop."""
import common  # noqa: F401
import torch
from calls import loops, per_call_interleaved
from s06_custom_op import bias_gelu  # noqa: F401


def loop(fn, k):
    def run():
        for _ in range(k):
            fn()
    return run


for n in (8, 1_000_000):
    x, b = torch.randn(n), torch.ones(n)
    k = loops(n)
    t = per_call_interleaved({
        "custom op": loop(lambda x=x, b=b: torch.ops.hw.bias_gelu(x, b), k),
        "torch ops": loop(lambda x=x, b=b: torch.nn.functional.gelu(x + b, approximate="tanh"), k),
    }, k=k)
    print(f"{n:9,d} elements: custom op {1e6 * t['custom op']:9.2f} us, "
          f"torch ops {1e6 * t['torch ops']:9.2f} us")
