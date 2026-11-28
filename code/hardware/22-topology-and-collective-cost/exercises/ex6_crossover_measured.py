"""Ring against recursive doubling on 4 loopback processes, at 1 to 16 MiB, to find where the
ring starts to win on this machine; and where the model with s02's ring-fitted constants
puts it. Measured on the laptop."""
import common  # noqa: F401
import torch
from lab.collectives import all_reduce
from loopback import run
from s02_validate import per_call

SIZES = [2**20, 2 * 2**20, 4 * 2**20, 8 * 2**20, 16 * 2**20]


def work(group):
    out = {}
    for n in SIZES:
        x = torch.ones(n // 4)
        for algo in ("ring", "doubling"):
            out[algo, n] = per_call(group, lambda a=algo, x=x: all_reduce(group, x, "sum", a), n)
    return out


if __name__ == "__main__":
    t = run(4, work)
    for n in SIZES:
        print(f"{n:11,d} bytes: ring {1e3 * t['ring', n]:6.2f} ms, doubling {1e3 * t['doubling', n]:6.2f} ms")
