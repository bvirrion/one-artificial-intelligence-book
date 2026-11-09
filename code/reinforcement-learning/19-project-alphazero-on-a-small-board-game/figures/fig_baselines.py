"""What each part buys, for the three reference seeds: random playouts with 50 simulations, the net alone, the net
with 50 simulations. Move accuracy on both sets, and the record against the solver."""
import numpy as np
from common import load, write_rows

ns = load("s09_baselines")
ns["solve"](ns["board"]())
sets = {"random": ns["positions"](200, False, 1), "strong": ns["positions"](200, True, 2)}
rows = []
for seed in range(3):
    net, rng = ns["trained"](seed)[0], np.random.default_rng(seed)
    playouts = ns["playout_evaluator"](rng)
    players = {"playouts": lambda g, e=playouts: ns["best_move"](ns["search"](g, e, 50)),
               "net": lambda g, n=net: ns["raw_move"](n, g), "search": ns["searcher"](net)}
    for name, choose in players.items():
        won, drawn, lost = ns["match"](choose, 40, np.random.default_rng(0))
        row = [seed, name, ns["accuracy"](choose, sets["random"]), ns["accuracy"](choose, sets["strong"]), won,
               drawn, lost]
        rows.append(row)
        print(row, flush=True)
write_rows("baselines_all.csv", ["seed", "player", "random", "strong", "won", "drawn", "lost"], rows)
summary = []
for x, name in enumerate(("playouts", "net", "search")):
    strong = [r[3] for r in rows if r[1] == name]
    lost = [r[6] for r in rows if r[1] == name]
    summary.append([x, name, float(np.median(strong)), min(strong), max(strong), int(np.median(lost)), min(lost),
                    max(lost)])
write_rows("baselines.csv", ["x", "player", "strong", "strong_lo", "strong_hi", "lost", "lost_lo", "lost_hi"], summary)
