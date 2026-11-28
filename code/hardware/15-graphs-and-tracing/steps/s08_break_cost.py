"""Ten elementwise operations compiled by torch.compile: whole, cut in two by an explicit
graph break, and cut inside the loop that writes them, against eager, at 1,000 and 16
million floats. A fresh compile cache; timed on this laptop, one thread, interleaved."""
import os
import shutil
import tempfile

CACHE = tempfile.mkdtemp(prefix="inductor-")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = CACHE      # no kernel from an earlier run is reused

import torch  # noqa: E402
import torch._dynamo as dynamo  # noqa: E402
from graphs import WARNINGS  # noqa: E402,F401  (one thread; dynamo's messages kept)
from lab.timing import interleave, ratio_interval  # noqa: E402


def steps(x, n):
    for _ in range(n):
        x = x * 1.01 + 0.5                        # two operations a turn
    return x


def chain(x):
    return steps(x, 5)                            # ten operations


def cut(x):
    x = steps(x, 2)
    dynamo.graph_break()                          # four operations before, six after
    return steps(x, 3)


def cut_in_loop(x):
    for i in range(5):
        if i == 2:
            dynamo.graph_break()                  # the same cut, inside the loop
        x = x * 1.01 + 0.5
    return x


for f in (chain, cut, cut_in_loop):
    dynamo.reset()
    e = dynamo.explain(f)(torch.randn(8))
    print(f"{f.__name__:11s}: {e.graph_count} graphs")
dynamo.reset()
fns = {"eager": chain, "whole": torch.compile(chain), "cut": torch.compile(cut),
       "cut in loop": torch.compile(cut_in_loop)}
for n, rounds, repeat in ((1_000, 25, 200), (16_000_000, 9, 3)):
    x = torch.randn(n)
    assert all(torch.allclose(f(x), chain(x)) for f in fns.values())
    calls = {k: (lambda f=f, x=x: f(x)) for k, f in fns.items()}
    runs = interleave(calls, rounds=rounds, repeat=repeat)
    unit, scale = ("us", 1e6) if n < 1e6 else ("ms", 1e3)
    print(f"{n:,d} floats, median {unit}: " + ", ".join(
        f"{k} {runs[k].median * scale:.1f}" for k in fns))
    for k in ("eager", "cut", "cut in loop"):
        r, lo, hi = ratio_interval(runs["whole"], runs[k])
        print(f"    {k:11s} / whole: {r:5.2f} [{lo:.2f}, {hi:.2f}]")
shutil.rmtree(CACHE)
