"""Ch. 25's goal-directed search: hill climbing on a learned predictor. Each round, every
molecule in the pool makes a few mutants, each one small edit that keeps the valences; the
pool keeps the best by prediction. The predictor is the only judge.

    mutate(g, rng) -> a Graph one edit away: an atom added, a bond made double or single, or
        an end atom's element changed; None if the edit drawn is not possible
    climb(predict, pool, rounds, rng, keep, smallest) -> the final pool, by prediction
"""
import mols
import numpy as np
from lab import molgraphs


def mutate(g, rng):
    atoms, bonds = list(g.atoms), [tuple(int(v) for v in b) for b in g.bonds]
    free = [mols.free(atoms, bonds, i) for i in range(len(atoms))]
    kind = rng.integers(4)
    if kind == 0:                                         # add an atom
        open_ = [i for i in range(len(atoms)) if free[i] > 0]
        u = open_[rng.integers(len(open_))] if open_ else None
        if u is None:
            return None
        element = "C" if atoms[u] != "C" else str(rng.choice(molgraphs.ELEMENTS))
        atoms.append(element)
        bonds.append((u, len(atoms) - 1, 1))
    elif kind in (1, 2):                                  # a bond made double, or single
        want = 1 if kind == 1 else 2
        rows = [k for k, (a, b, o) in enumerate(bonds) if o == want
                and (want == 2 or (free[a] > 0 and free[b] > 0))]
        if not rows:
            return None
        k = rows[rng.integers(len(rows))]
        a, b, _ = bonds[k]
        bonds[k] = (a, b, 3 - want)
    else:                                                 # an end atom's element
        ends = [i for i in range(len(atoms)) if molgraphs.degree(g)[i] == 1]
        i = ends[rng.integers(len(ends))] if ends else None
        if i is None:
            return None
        bond = next(o for a, b, o in bonds if i in (a, b))
        other = next(a if b == i else b for a, b, o in bonds if i in (a, b))
        choices = [e for e in molgraphs.ELEMENTS if e != atoms[i]
                   and molgraphs.VALENCE[e] >= bond and (e == "C" or atoms[other] == "C")]
        if not choices:
            return None
        atoms[i] = str(rng.choice(choices))
    return molgraphs.Graph(atoms, np.array(sorted(bonds), int).reshape(-1, 3))


def climb(predict, pool, rounds, rng, keep=50, smallest=12, children=4):
    for _ in range(rounds):
        out = list(pool)
        for g in pool:
            for _ in range(children):
                m = mutate(g, rng)
                if m is not None and m.n >= smallest:
                    out.append(m)
        names, unique = set(), []
        for g in out:
            name = mols.canonical(g)
            if name not in names:
                names.add(name)
                unique.append(g)
        said = predict(unique)
        pool = [unique[k] for k in np.argsort(-said)[:keep]]
    return pool
