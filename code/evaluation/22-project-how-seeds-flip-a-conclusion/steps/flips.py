"""Ch. 22's resampling. A design fixes how many seeds each method gets, how large a test set
is, and how many learning rates each method may try; everything it leaves to chance is drawn
again, from the grid, for every comparison it could have produced."""
import functools
import random

import torch
from grid import DEFAULT, RATES, SEEDS, grid


@functools.cache
def cells(task, method):
    """{rate: (validation accuracy per seed, test results as seeds x items)}."""
    g = grid()
    return {lr: (torch.tensor([g[task, method, lr, s][0] for s in SEEDS]),
                 torch.stack([g[task, method, lr, s][1] for s in SEEDS]))
            for lr in RATES[task]}


def tuned(task, method, rates, seeds):
    """The rate with the best mean validation accuracy on these seeds; a tie goes to the
    first rate tried."""
    c = cells(task, method)
    return max(rates, key=lambda lr: c[lr][0][seeds].mean().item())


def accuracy(task, method, lr, seeds, items):
    """Test accuracy in points, averaged over the seeds, on the chosen items."""
    return 100 * cells(task, method)[lr][1][seeds][:, items].mean().item()


def pool(task):
    return cells(task, "A")[DEFAULT[task]][1].shape[1]


@functools.cache
def truth(task):
    """B minus A with all ten seeds, all four rates and the whole test pool."""
    seeds, items = list(SEEDS), list(range(pool(task)))
    a, b = (accuracy(task, m, tuned(task, m, RATES[task], seeds), seeds, items) for m in "AB")
    return b - a


def draw(task, rng, seeds=1, frac=1.0, budget=(1, 4)):
    """One table a paper could have printed: B minus A in points, each method on its own
    seeds, both on one test set drawn from the pool, each tuned within its budget."""
    n = pool(task)
    items = rng.choices(range(n), k=round(frac * n))  # a test set of this size, drawn anew
    out = []
    for method, k in zip("AB", budget, strict=True):
        s = rng.choices(list(SEEDS), k=seeds)  # seeds drawn anew, with replacement
        rates = [DEFAULT[task]] if k == 1 else rng.sample(RATES[task], k)
        out.append(accuracy(task, method, tuned(task, method, rates, s), s, items))
    return out[1] - out[0]


def reversal(task, n=2000, seed=0, **design):
    """The share of n tables from this design whose sign is opposite to the truth's."""
    rng = random.Random(seed)
    sign = 1 if truth(task) > 0 else -1
    return sum(sign * draw(task, rng, **design) < 0 for _ in range(n)) / n


def claim(task, seeds=SEEDS, by="validation", n=2000, seed=0):
    """B minus A with each method tuned over all four rates on these seeds, by validation or
    by the test pool itself, and a 95% interval from resampling each method's seeds and the
    test items together. Returns (estimate, low, high, the two rates)."""
    seeds, items = list(seeds), list(range(pool(task)))

    def pick(m):
        if by == "validation":
            return tuned(task, m, RATES[task], seeds)
        return max(RATES[task], key=lambda lr: accuracy(task, m, lr, seeds, items))

    lr = {m: pick(m) for m in "AB"}
    a, b = (accuracy(task, m, lr[m], seeds, items) for m in "AB")
    est = b - a
    rng, boot = random.Random(seed), []
    for _ in range(n):
        it = rng.choices(items, k=len(items))
        a, b = (accuracy(task, m, lr[m], rng.choices(seeds, k=len(seeds)), it) for m in "AB")
        boot.append(b - a)
    boot.sort()
    return est, boot[round(0.025 * n)], boot[round(0.975 * n) - 1], lr
