"""Exercise 7: a league in matrix form. Each round adds a main player, the best response to the whole league, and a
main exploiter, the best response to the current main player only; against PSRO with the uniform and Nash
meta-solvers."""
import numpy as np
from _load import load

ns = load("s12_psro.py")
A = ns["cyclic_game"](200)


def mixture(population):
    sigma = np.zeros(len(A))
    np.add.at(sigma, population, 1 / len(population))
    return sigma


main, league = [0], [0]
for r in range(60):
    exploiter = int(A[:, main[-1]].argmax())
    new_main = int((A @ mixture(league)).argmax())
    main.append(new_main)
    league += [new_main, exploiter]
    if r + 1 in (20, 40, 60):
        print(f"league, round {r + 1} ({2 * (r + 1)} best responses): exploitability of the main players' mixture "
              f"{ns['exploitability'](A, mixture(main)):.3f}, "
              f"of the whole league {ns['exploitability'](A, mixture(league)):.3f}")
for name in ("uniform (fictitious play)", "Nash (double oracle)"):
    history = ns["psro"](A, ns["SOLVERS"][name], 121)
    print(f"PSRO, {name}: " + ", ".join(f"{history[t][1]:.3f} after {t} best responses" for t in (40, 80, 120)))
