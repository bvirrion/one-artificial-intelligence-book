"""Exploitability of the population's meta-strategy against PSRO iterations, for the three meta-solvers of s12."""
from common import load, write_rows

ns = load("s12_psro")
A = ns["cyclic_game"](200)
histories = {name: ns["psro"](A, solver, 120) for name, solver in ns["SOLVERS"].items()}
names = ["last", "uniform", "nash"]
write_rows("psro.csv", ["iteration", *names],
           [[t, *(max(h[t][1], 1e-3) for h in histories.values())] for t in range(120)])  # 0 drawn at the floor 1e-3
for name, h in zip(names, histories.values(), strict=True):
    print(name, [round(float(h[t][1]), 3) for t in (10, 40, 80, 119)])
