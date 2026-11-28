"""Weekend problem: which test shapes catch which of s12's four mutants? Each candidate shape
(r, c) runs the add on r x c elements, the softmax on an r x c matrix of logits (standard normal
times 30) and the matmul of an r x c matrix by a c x 3 one. Then the smallest sets of candidates
that catch all four mutants, and the candidates that catch none. Interpreted, never timed."""
import itertools
import warnings

import common  # noqa: F401
import torch
from mutants import MUTANTS
from s01_add import add
from s04_softmax import softmax
from s07_matmul import matmul

CANDIDATES = [(1, 1), (1, 256), (2, 128), (4, 64), (16, 16), (3, 5), (1, 1000), (8, 33),
              (64, 64), (33, 17), (40, 40)]
warnings.simplefilter("ignore", RuntimeWarning)   # the softmax mutant overflows, by design


def failures(shape, fns):
    r, c = shape
    g = torch.Generator().manual_seed(r * 1000 + c)
    add_fn, softmax_fn, matmul_fn = fns
    x, y = torch.randn(r * c, generator=g), torch.randn(r * c, generator=g)
    logits = torch.randn(r, c, generator=g) * 30
    a, b = torch.randn(r, c, generator=g), torch.randn(c, 3, generator=g)
    return {"add": not torch.equal(add_fn(x, y), x + y),
            "softmax": not torch.allclose(softmax_fn(logits), torch.softmax(logits, 1),
                                          atol=1e-6),
            "matmul": not torch.allclose(matmul_fn(a, b), a @ b, atol=1e-4, rtol=1e-4)}


def main():
    assert not any(any(failures(s, (add, softmax, matmul)).values()) for s in CANDIDATES)
    catches = {}
    for shape in CANDIDATES:
        caught = {name for name, fns in MUTANTS.items() if any(failures(shape, fns).values())}
        catches[shape] = caught
        print(f"{str(shape):10s} catches {len(caught)}: {', '.join(sorted(caught)) or '-'}")
    for size in range(1, len(CANDIDATES) + 1):
        covers = [s for s in itertools.combinations(CANDIDATES, size)
                  if set().union(*(catches[x] for x in s)) == set(MUTANTS)]
        if covers:
            print(f"smallest sets catching all four: {size} shapes, {len(covers)} such sets;"
                  f" first: {covers[0]}")
            break
    print("catch nothing:", [s for s in CANDIDATES if not catches[s]] or "none")
    for name in MUTANTS:
        print(f"{name:22s}: caught by {sum(name in c for c in catches.values()):2d} of"
              f" {len(CANDIDATES)} candidates")


if __name__ == "__main__":
    main()
