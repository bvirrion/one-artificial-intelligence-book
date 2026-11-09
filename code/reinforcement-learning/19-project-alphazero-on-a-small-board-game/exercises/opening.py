"""Exercise 3: the first move. The solver's value of each opening column, and what each seed's net plays there,
alone and with 50 simulations; seed 0's priors, value and search at the root; then the record of seed 0 as first
and as second player."""
import numpy as np
from _load import load

ns = load("s11_budget.py")
empty = ns["board"]()
ns["solve"](empty)
print("values of the first move, column 0 to 4:", ns["move_values"](empty))
for seed in range(3):
    net = ns["trained"](seed)[0]
    print(f"seed {seed}: the net alone opens in column {ns['raw_move'](net, empty)}, with search in column "
          f"{ns['searcher'](net)(empty)}")
net = ns["trained"](0)[0]
priors, value = ns["evaluate"](net, empty)
print("seed 0 on the empty board: priors", {m: round(float(p), 3) for m, p in priors.items()}, f"value {value:+.3f}")
for simulations in (50, 800):
    root = ns["search"](empty, lambda g: ns["evaluate"](net, g), simulations)
    print(f"  {simulations} simulations: visits", {m: ch.visits for m, ch in root.children.items()},
          "mean value for the first player", {m: round(ch.q(), 2) for m, ch in root.children.items()})
choose, rng, record = ns["searcher"](net), np.random.default_rng(0), {1: [0, 0, 0], -1: [0, 0, 0]}
for i in range(40):
    game, ours = empty, 1 if i % 2 == 0 else -1
    while game.winner() is None:
        if game.player == ours:
            game = game.play(choose(game))
        else:
            values = ns["move_values"](game)
            game = game.play(int(rng.choice([m for m, v in values.items() if v == max(values.values())])))
    record[ours][{ours: 0, 0: 1}.get(game.winner(), 2)] += 1
print(f"seed 0 with search: as first player won, drawn, lost {record[1]}; as second {record[-1]}")
