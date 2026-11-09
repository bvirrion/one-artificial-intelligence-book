import numpy as np
from scipy.optimize import linprog


def cyclic_game(n, seed=0):
    """A symmetric zero-sum game of n pure strategies, payoff A[i, j] to i against j with A = -A.T: a random part,
    full of cycles, on top of a ladder of strengths."""
    rng = np.random.default_rng(seed)
    G, strength = rng.normal(size=(n, n)), np.sort(rng.normal(size=n))
    return G - G.T + 0.5 * (strength[:, None] - strength[None, :])


def nash(M):
    """The row player's maximin mixture of the matrix game M, by linear programming."""
    m, n = M.shape
    res = linprog(np.r_[np.zeros(m), -1.0], A_ub=np.c_[-M.T, np.ones(n)], b_ub=np.zeros(n),
                  A_eq=np.r_[np.ones(m), 0.0][None], b_eq=[1.0], bounds=[(0, None)] * m + [(None, None)])
    return np.maximum(res.x[:m], 0) / np.maximum(res.x[:m], 0).sum()


def exploitability(A, sigma):
    """For a symmetric zero-sum game, of value 0: what a best response to sigma earns, counted for both seats."""
    return 2 * (A @ sigma).max()


def psro(A, meta_solver, iterations):
    """Policy-space response oracles in matrix form. The population starts with strategy 0; each iteration solves the
    game restricted to the population for a meta-strategy, then adds the best response to it."""
    population, history = [0], []
    for _ in range(iterations):
        weights = meta_solver(A[np.ix_(population, population)])
        sigma = np.zeros(len(A))
        np.add.at(sigma, population, weights)
        history.append((len(set(population)), exploitability(A, sigma)))
        population.append(int((A @ sigma).argmax()))  # the oracle: here an exact best response
    return history


SOLVERS = {"last only (self-play)": lambda M: np.eye(len(M))[-1],
           "uniform (fictitious play)": lambda M: np.full(len(M), 1 / len(M)),
           "Nash (double oracle)": nash}


A = cyclic_game(200)
support = int((nash(A) > 1e-9).sum())
print(f"200 strategies; the full game's equilibrium uses {support} of them")
for name, solver in SOLVERS.items():
    history = psro(A, solver, 120)
    print(f"{name:26s}: exploitability " + ", ".join(f"{history[t][1]:.3f} ({history[t][0]} distinct) at {t}"
                                                       for t in (10, 40, 80, 119)))
    exact = next((t for t, (_, e) in enumerate(history) if e < 1e-9), None)
    if exact is not None:
        print(f"{'':26s}  an exact equilibrium of the full game at iteration {exact}, "
              f"from {history[exact][0]} strategies")
