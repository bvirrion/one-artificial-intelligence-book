import numpy as np
from lab.rl_games import ConnectK, move_values


def playout(game, rng):
    """Play uniformly random moves to the end. Returns the winner: 1, -1, or 0 for a draw."""
    while (w := game.winner()) is None:
        moves = game.legal()
        game = game.play(moves[rng.integers(len(moves))])
    return w


def flat_monte_carlo(game, playouts, rng):
    """Score each legal move by the mean result of playouts after it, for the player making it; play the best."""
    moves = game.legal()
    scores = {m: np.mean([playout(game.play(m), rng) * game.player for _ in range(playouts // len(moves))])
              for m in moves}
    return max(scores, key=scores.get), scores


def test_positions(n, seed=0):
    """n positions from random play, each with a choice that matters: not every move has the same value."""
    rng, found = np.random.default_rng(seed), []
    while len(found) < n:
        game = ConnectK(3, 3, 3)
        for _ in range(rng.integers(0, 6)):
            if game.winner() is not None:
                break
            game = game.play(rng.choice(game.legal()))
        if game.winner() is None and len(set(move_values(game).values())) > 1:
            found.append(game)
    return found


def error_rate(choose, positions):
    """The share of positions where the chosen move is worse than the best, as the solver says."""
    wrong = 0
    for game in positions:
        values = move_values(game)
        wrong += values[choose(game)] < max(values.values())
    return wrong / len(positions)


_MEMO = {}


def random_value(game):
    """The exact expected result of uniformly random play from here, for the player to move: the value flat Monte
    Carlo estimates, with infinitely many playouts."""
    if game.key not in _MEMO:
        w = game.winner()
        if w is not None:
            _MEMO[game.key] = w * game.player
        else:
            _MEMO[game.key] = -np.mean([random_value(game.play(m)) for m in game.legal()])
    return _MEMO[game.key]


def flat_limit(game):
    """The move flat Monte Carlo converges to: the best against an opponent who plays at random."""
    return max(game.legal(), key=lambda m: -random_value(game.play(m)))


positions = test_positions(100)
print(f"flat Monte Carlo's limit: a worse move than the best in {error_rate(flat_limit, positions):.0%} of 100")
game = next(g for g in positions if flat_limit(g) not in
            [m for m, v in move_values(g).items() if v == max(move_values(g).values())])
print(game)
print(f"{'X' if game.player == 1 else 'O'} to move")
rng = np.random.default_rng(2)
_, sampled = flat_monte_carlo(game, 10_000 * len(game.legal()), rng)
for m, v in move_values(game).items():
    print(f"  move {m}: solver {v:+d}; against random play {-random_value(game.play(m)):+.3f}; "
          f"sampled from 10,000 playouts {sampled[m]:+.3f}")
