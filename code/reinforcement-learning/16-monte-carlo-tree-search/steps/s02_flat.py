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


positions, rng = test_positions(100), np.random.default_rng(1)
for playouts in (10, 100, 1000):
    rate = error_rate(lambda g, n=playouts: flat_monte_carlo(g, n, rng)[0], positions)
    print(f"flat Monte Carlo, {playouts:4d} playouts per position: a worse move than the best in {rate:.0%} of 100")
