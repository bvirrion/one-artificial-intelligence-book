"""Exercise 6: how many different games the 40 games of the acceptance test contain, against the solver as it plays
there (at random among its best moves) and against a solver that always plays its first best move."""
import numpy as np
from _load import load

ns = load("s11_budget.py")
ns["solve"](ns["board"]())
choose = ns["searcher"](ns["trained"](0)[0])
for label, pick in (("at random among the best", lambda best, rng: int(rng.choice(best))),
                    ("always the first best", lambda best, rng: best[0])):
    rng, games, record = np.random.default_rng(0), set(), [0, 0, 0]
    for i in range(40):
        game, ours, moves = ns["board"](), 1 if i % 2 == 0 else -1, []
        while game.winner() is None:
            if game.player == ours:
                move = choose(game)
            else:
                values = ns["move_values"](game)
                move = pick([m for m, v in values.items() if v == max(values.values())], rng)
            game, moves = game.play(move), moves + [move]
        games.add(tuple(moves))
        record[{ours: 0, 0: 1}.get(game.winner(), 2)] += 1
    print(f"solver {label:24s}: {len(games):2d} distinct games of 40; won, drawn, lost {tuple(record)}")
