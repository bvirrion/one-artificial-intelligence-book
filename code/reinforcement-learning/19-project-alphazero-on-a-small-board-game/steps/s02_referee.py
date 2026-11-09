import numpy as np
from lab.rl_games import ConnectK, move_values, solve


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


def positions(n, strong, seed):
    """n positions where the choice of move matters. From random play, or from strong play: the solver against
    itself, at random among its best moves. Each starts from the empty board and stops after a random number of
    moves."""
    rng, found = np.random.default_rng(seed), []
    while len(found) < n:
        game = board()
        for _ in range(rng.integers(0, 16)):
            if game.winner() is not None:
                break
            values = move_values(game) if strong else {m: 0 for m in game.legal()}
            game = game.play(int(rng.choice([m for m, v in values.items() if v == max(values.values())])))
        if game.winner() is None and len(set(move_values(game).values())) > 1:
            found.append(game)
    return found


def accuracy(choose, games):
    """Move accuracy: the share of positions where the chosen move is one of the solver's best."""
    return float(np.mean([move_values(g)[choose(g)] == max(move_values(g).values()) for g in games]))


def tactics(game, rng):
    """A one-move lookahead: win now if possible, else block the opponent's win, else a random column."""
    for player in (game.player, -game.player):
        turn = ConnectK(game.rows, game.cols, game.k, True, game.board, player)
        for m in game.legal():
            if turn.play(m).winner() == player:
                return m
    return int(rng.choice(game.legal()))


solve(board())
rng = np.random.default_rng(0)
sets = {"random play": positions(200, False, 1), "strong play": positions(200, True, 2)}
for name, games in sets.items():
    choices = np.mean([len(g.legal()) for g in games])
    best = np.mean([list(move_values(g).values()).count(max(move_values(g).values())) for g in games])
    print(f"{name}: 200 positions, {choices:.1f} legal moves and {best:.1f} best moves on average")
for player, choose in (("random player", lambda g: int(rng.choice(g.legal()))),
                       ("one-move lookahead", lambda g: tactics(g, rng))):
    print(f"{player:18s}: move accuracy " + ", ".join(f"{accuracy(choose, games):.0%} on {name}"
                                                       for name, games in sets.items()))
