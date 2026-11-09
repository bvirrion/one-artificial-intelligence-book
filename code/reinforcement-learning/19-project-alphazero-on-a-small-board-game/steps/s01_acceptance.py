import numpy as np
from lab.rl_games import ConnectK, move_values, solve, table_size


def board():
    """Four in a row on 4 rows and 5 columns, with gravity: a move names a column."""
    return ConnectK(4, 5, 4, gravity=True)


def match(choose, games, rng):
    """games against the solver, which plays at random among its best moves; our side moves first in half of them.
    Returns (won, drawn, lost)."""
    tally = [0, 0, 0]
    for i in range(games):
        game, ours = board(), 1 if i % 2 == 0 else -1
        while game.winner() is None:
            if game.player == ours:
                game = game.play(choose(game))
            else:
                values = move_values(game)
                best = [m for m, v in values.items() if v == max(values.values())]
                game = game.play(int(rng.choice(best)))
        tally[{ours: 0, 0: 1}.get(game.winner(), 2)] += 1
    return tuple(tally)


def acceptance(choose, games=40, max_losses=30, seed=0):
    """The acceptance test: at most max_losses of 40 games lost against the solver, a bar set from the reference
    run (its worst seed lost 28) to catch broken code, not to promise a score."""
    record = match(choose, games, np.random.default_rng(seed))
    return record[2] <= max_losses, record


value = solve(board())
print(f"the empty board is worth {value:+d} for the first player; the solver stored {table_size(board()):,} positions")
rng = np.random.default_rng(0)
for name, choose in (("random player", lambda g: int(rng.choice(g.legal()))),
                     ("the solver itself", lambda g: max(move_values(g), key=move_values(g).get))):
    passed, (won, drawn, lost) = acceptance(choose)
    print(f"{name:17s}: won {won:2d}, drawn {drawn:2d}, lost {lost:2d} of 40: {'PASS' if passed else 'FAIL'}")
