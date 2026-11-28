"""Testing kernels that cannot be timed: s01's add, s04's softmax and s07's matmul against torch
over 30 shapes chosen to be awkward (1, odd, prime, one past a power of two, tall, wide), then
four mutants, each a plausible bug, which the same tests must catch."""
import warnings

import torch
from mutants import MUTANTS
from s01_add import add
from s04_softmax import softmax
from s07_matmul import matmul

SIZES = [1, 2, 3, 7, 31, 32, 33, 63, 65, 100, 127, 129, 255, 257, 1000]
SHAPES = [(1, 1), (1, 129), (129, 1), (3, 1000), (17, 33), (64, 64), (65, 63), (2, 257),
          (37, 1000), (5, 4097), (31, 31), (100, 3), (7, 7), (13, 127), (1, 1024)]
g = torch.Generator().manual_seed(0)
warnings.simplefilter("ignore", RuntimeWarning)  # the softmax mutant overflows, by design


def checks(add_fn, softmax_fn, matmul_fn):
    """Which of the three properties fail; empty when all hold."""
    failed = set()
    for n in SIZES:
        x, y = torch.randn(n, generator=g), torch.randn(n, generator=g)
        if not torch.equal(add_fn(x, y), x + y):
            failed.add("add")
    for r, c in SHAPES:
        x = torch.randn(r, c, generator=g) * 30    # logits large enough to overflow exp
        if not torch.allclose(softmax_fn(x), torch.softmax(x, 1), atol=1e-6):
            failed.add("softmax")
        a, b = torch.randn(r, c, generator=g), torch.randn(c, r % 7 + 1, generator=g)
        if not torch.allclose(matmul_fn(a, b), a @ b, atol=1e-4, rtol=1e-4):
            failed.add("matmul")
    return failed


print(f"{len(SIZES)} sizes and {len(SHAPES)} shapes; the kernels as written fail:",
      sorted(checks(add, softmax, matmul)) or "nothing")
for name, (add_fn, softmax_fn, matmul_fn) in MUTANTS.items():
    print(f"mutant {name:22s}: caught by {sorted(checks(add_fn, softmax_fn, matmul_fn))}")
