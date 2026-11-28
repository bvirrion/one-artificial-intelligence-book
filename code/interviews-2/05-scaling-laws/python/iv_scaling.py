"""Seeded mechanics behind the answers of Book 21, chapter 5: an invented law with a floor, compute-optimal sizes,
isoFLOP penalties, sizing with inference counted, fits to seeded synthetic runs with lab.scaling, bootstrap
intervals, an embedding-count artefact, and accuracy as a steep function of the loss."""
import math

import numpy as np
from lab.scaling import Law, bootstrap_law, compute_optimal, fit_best, fit_law
from scipy.optimize import brentq, minimize_scalar

# The invented law of the chapter's stems: L = E + A / N^a + B / D^b, N parameters, D tokens, nats per token.
TRUE = {"E": 1.8, "A": 300.0, "a": 0.32, "B": 500.0, "b": 0.30}
LAW = Law("hoffmann", dict(TRUE), 0.0, 0)


def loss(N, D, law: Law = LAW):
    return law.predict(N, D)


def optimum(C: float, law: Law = LAW) -> tuple[float, float, float]:
    N, D = compute_optimal(law, C)
    return N, D, float(law.predict(N, D))


def off_optimum(C: float, factor: float, law: Law = LAW) -> float:
    """Extra loss of a model `factor` times the optimal size, trained on the tokens the same budget buys."""
    N, D, L = optimum(C, law)
    n = N * factor
    return float(law.predict(n, C / (6 * n)) - L)


def tokens_for(N: float, target: float, law: Law = LAW) -> float:
    """Tokens a model of N parameters needs to reach `target` loss (inf if it cannot)."""
    p = law.params
    rest = target - p["E"] - p["A"] * N ** -p["a"]
    return math.inf if rest <= 0 else (p["B"] / rest) ** (1 / p["b"])


def lifetime_optimum(target: float, served: float, law: Law = LAW) -> tuple[float, float, float]:
    """The size minimising training (6ND) plus inference (2N per served token) FLOPs at a given final loss.
    Returns (N, D, total FLOPs)."""
    def cost(logn):
        n = math.exp(logn)
        d = tokens_for(n, target, law)
        return 6 * n * d + 2 * n * served if math.isfinite(d) else 1e60
    r = minimize_scalar(cost, bounds=(math.log(1e8), math.log(1e13)), method="bounded",
                        options={"xatol": 1e-9})
    n = math.exp(r.x)
    return n, tokens_for(n, target, law), cost(r.x)


def train_only(target: float, law: Law = LAW) -> tuple[float, float]:
    """The size minimising training FLOPs alone at a given final loss: (N, D)."""
    def cost(logn):
        n = math.exp(logn)
        d = tokens_for(n, target, law)
        return 6 * n * d if math.isfinite(d) else 1e60
    r = minimize_scalar(cost, bounds=(math.log(1e8), math.log(1e13)), method="bounded", options={"xatol": 1e-9})
    n = math.exp(r.x)
    return n, tokens_for(n, target, law)


# ---------------------------------------------------------------- seeded synthetic runs
def runs(budgets=(1e17, 3e17, 1e18, 3e18, 1e19), factors=(0.25, 0.5, 1, 2, 4), noise=0.01, seed=0, law=LAW):
    """Runs of an isoFLOP grid: at each budget, models at `factors` times the optimal size, with Gaussian noise on
    the measured loss. Rows are lab.scaling's dicts."""
    rng = np.random.default_rng(seed)
    rows = []
    for C in budgets:
        N0, _ = compute_optimal(law, C)
        for f in factors:
            n = N0 * f
            d = C / (6 * n)
            rows.append({"parameters": n, "tokens_seen": d, "held_out": float(law.predict(n, d) + noise * rng.normal()),
                         "budget": C})
    return rows


def fits(rows):
    return fit_best(rows, "hoffmann"), fit_law(rows, "line")


def band(rows, N, D, n=200, seed=0, level=0.9):
    s = bootstrap_law(rows, "hoffmann", n=n, seed=seed)
    return s.interval(N, D, level), s


# ---------------------------------------------------------------- counting parameters
def embedding_artefact(ds=(64, 128, 256, 512, 1024), vocab=50_000, blocks=None, a=0.32, A=300.0, seed=0):
    """Models of width d and 12 * d^2 parameters per block (blocks = d / 64 by default), measured at their
    converged loss E + A / N_body^a with N_body the non-embedding count. Fit a slope on the total count instead,
    and on the body count. Returns rows and the two fitted exponents of the reducible loss."""
    rows = []
    for d in ds:
        nb = blocks or d // 64
        body = 12 * nb * d * d
        total = body + 2 * vocab * d
        rows.append((d, body, total, A * body ** -a))
    red = np.array([r[3] for r in rows])
    slope_total = -np.polyfit(np.log([r[2] for r in rows]), np.log(red), 1)[0]
    slope_body = -np.polyfit(np.log([r[1] for r in rows]), np.log(red), 1)[0]
    return rows, float(slope_total), float(slope_body)


# ---------------------------------------------------------------- downstream accuracy
def accuracy(L, mid=2.3, width=0.05, floor=0.25):
    """A four-way multiple-choice accuracy as a logistic function of the loss: chance below, near 1 above."""
    return floor + (1 - floor) / (1 + np.exp((np.asarray(L, float) - mid) / width))


def loss_at_compute(C, law: Law = LAW):
    return optimum(C, law)[2]


def compute_for_loss(target, law: Law = LAW):
    return math.exp(brentq(lambda lc: loss_at_compute(math.exp(lc), law) - target, math.log(1e15), math.log(1e30)))
