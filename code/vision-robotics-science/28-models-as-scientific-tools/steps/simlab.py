"""Ch. 28's simulated laboratory: 1,000 different generated molecules (lab.molgraphs), each
with an exact, invented property, the Hueckel gap, which the lab measures with noise, one
candidate per hour. And the loops that choose what to measure next.

    Lab(n=1000, seed=28, noise=0.05, distinct=True): .graphs .keys .draws .x (descriptors)
        .truth .hits (the top 1 %); distinct=False keeps the molecules as drawn, repeats too
        .measure(i, rng) -> truth[i] + noise
    descriptors(g) -> 14 numbers a model may read
    random_search(lab, budget, rng) -> order of measured candidates
    closed_loop(lab, budget, rng, surrogate="gp", batch=1, diverse=False, start=10,
        stop_at_hit=False) -> order of measured candidates, and the values measured
    hours_to_hit(lab, order) -> hours until a top-1 % candidate is measured (budget + 1 if
        never)
    replicate(lab, order, seen, rng, top=3, times=3) -> the pick and its mean, after
        re-measuring the top few
"""
import numpy as np
from lab import molgraphs
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel


def descriptors(g):
    onehot = (g.atoms[:, None] == np.array(molgraphs.ELEMENTS)[None]).sum(0)
    orders = np.bincount(g.bonds[:, 2], minlength=3)[1:]
    pairs = [(a, b) for a, b, _ in g.bonds]
    hetero = sum(g.atoms[a] != "C" or g.atoms[b] != "C" for a, b in pairs)
    deg = molgraphs.degree(g)
    return np.array([g.n, *onehot, *orders, molgraphs.ring_count(g), hetero,
                     molgraphs.hydrogens(g).sum(), (deg == 1).sum(), (deg == 3).sum(),
                     (deg == 4).sum(), g.n % 2, molgraphs.in_ring(g).sum()], float)


def _key(g):                                  # the same molecule drawn twice has the same key
    h = np.diag([molgraphs.ONSITE[a] for a in g.atoms]) - molgraphs.adjacency(g)
    return tuple(np.round(np.linalg.eigvalsh(h), 6)) + tuple(descriptors(g))


class Lab:
    def __init__(self, n=1000, seed=28, noise=0.05, distinct=True):
        self.graphs, seen, k = [], set(), 0
        while len(self.graphs) < n:            # 1,000 molecules; with distinct, no repeats
            g = molgraphs.make_molecule(seed * 1_000_003 + k)
            k += 1
            if not (distinct and _key(g) in seen):
                seen.add(_key(g))
                self.graphs.append(g)
        self.keys, self.draws = [_key(g) for g in self.graphs], k
        self.truth = np.array([molgraphs.huckel_gap(g) for g in self.graphs])
        x = np.stack([descriptors(g) for g in self.graphs])
        self.x = (x - x.mean(0)) / (x.std(0) + 1e-9)
        self.hits = self.truth >= np.sort(self.truth)[-n // 100]
        self.noise = noise

    def measure(self, i, rng):
        return self.truth[i] + self.noise * rng.normal()


def random_search(lab, budget, rng):
    return rng.permutation(len(lab.truth))[:budget]


def _fit(kind, x, y, seed):                    # kind: "gp" or "forest"
    if kind == "gp":
        kernel = RBF(3.0) + WhiteKernel(0.01)
        return GaussianProcessRegressor(kernel, normalize_y=True, optimizer=None).fit(x, y)
    return RandomForestRegressor(50, min_samples_leaf=2, random_state=seed).fit(x, y)


def _predict(kind, model, x):
    if kind == "gp":
        return model.predict(x, return_std=True)
    each = np.stack([t.predict(x) for t in model.estimators_])
    return each.mean(0), each.std(0) + 1e-6


def expected_improvement(mu, sd, best):
    z = (mu - best) / sd
    return (mu - best) * norm.cdf(z) + sd * norm.pdf(z)


def closed_loop(lab, budget, rng, surrogate="gp", batch=1, diverse=False, start=10,
                stop_at_hit=False):
    order = list(rng.permutation(len(lab.truth))[:start])
    seen = [lab.measure(i, rng) for i in order]
    while len(order) < budget and not (stop_at_hit and lab.hits[order].any()):
        model = _fit(surrogate, lab.x[order], np.array(seen), int(rng.integers(1 << 30)))
        mu, sd = _predict(surrogate, model, lab.x)
        score = expected_improvement(mu, sd, max(seen))
        score[order] = -np.inf
        picks = []
        for _ in range(min(batch, budget - len(order))):
            k = int(np.argmax(score))
            picks.append(k)
            score[k] = -np.inf
            if diverse:                        # skip candidates too like one already picked
                near = np.linalg.norm(lab.x - lab.x[k], axis=1) < 1.0
                score[near] = -np.inf
        order += picks
        seen += [lab.measure(i, rng) for i in picks]
    return np.array(order), np.array(seen)


def hours_to_hit(lab, order):
    found = np.flatnonzero(lab.hits[order])
    return int(found[0]) + 1 if len(found) else len(order) + 1


def replicate(lab, order, seen, rng, top=3, times=3):
    """Re-measure the `top` best-measured candidates `times` more each; pick the best mean,
    and report that mean, not the first measurement."""
    best = order[np.argsort(seen)[-top:]]
    means = [np.mean([lab.measure(i, rng) for _ in range(times)]) for i in best]
    return best[int(np.argmax(means))], max(means)
