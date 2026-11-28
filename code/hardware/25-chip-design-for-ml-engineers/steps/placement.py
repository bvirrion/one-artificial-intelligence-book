"""A toy macro placement: macros on the sites of a square grid, one per site, nets that join
two to four macros, and three placers judged by half-perimeter wirelength (HPWL)."""
import math
import random


def netlist(macros=16, nets=48, seed=0):
    rng = random.Random(seed)
    return [rng.sample(range(macros), rng.randint(2, 4)) for _ in range(nets)]


def hpwl(nets, where):
    """Sum over nets of the half-perimeter of the box around their macros' sites."""
    total = 0
    for net in nets:
        xs, ys = [where[m][0] for m in net], [where[m][1] for m in net]
        total += max(xs) - min(xs) + max(ys) - min(ys)
    return total


def random_place(macros, side, rng):
    sites = rng.sample([(x, y) for x in range(side) for y in range(side)], macros)
    return dict(enumerate(sites))


def greedy(nets, macros, side):
    """Most-connected macro first, each at the free site that adds the least wirelength."""
    degree = [sum(m in net for net in nets) for m in range(macros)]
    where, free = {}, [(x, y) for x in range(side) for y in range(side)]
    for m in sorted(range(macros), key=lambda m: -degree[m]):
        mine = [net for net in nets if m in net]
        where[m] = min(free, key=lambda site, m=m, mine=mine: added(mine, where, m, site))
        free.remove(where[m])
    return where


def added(mine, where, m, site):
    """The wirelength of m's nets, counting only the macros already placed, with m at site."""
    placed = {**where, m: site}
    return hpwl([[k for k in net if k in placed] for net in mine], placed)


def anneal(nets, macros, side, steps=20000, seed=0, t0=4.0, t1=0.05):
    """Simulated annealing: move a macro to a random site, swapping with any macro there."""
    rng = random.Random(seed)
    where = random_place(macros, side, rng)
    at = {site: m for m, site in where.items()}
    cost = hpwl(nets, where)
    for i in range(steps):
        temp = t0 * (t1 / t0) ** (i / steps)
        m, site = rng.randrange(macros), (rng.randrange(side), rng.randrange(side))
        other, old = at.get(site), where[m]
        where[m] = site
        if other is not None:
            where[other] = old
        new = hpwl(nets, where)
        if new <= cost or rng.random() < math.exp((cost - new) / temp):
            cost = new
            at.pop(old)
            at[site] = m
            if other is not None:
                at[old] = other
        else:
            where[m] = old
            if other is not None:
                where[other] = site
    return where
