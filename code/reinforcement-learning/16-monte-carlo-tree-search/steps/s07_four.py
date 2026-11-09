import math

import numpy as np
from lab.rl_games import ConnectK, move_values, solve, table_size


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


class Node:
    """A position in the tree: its children by move, the moves not yet tried, and the visits and total result of the
    playouts that passed through it, scored for the player who moved into it: 1 a win, 0.5 a draw, 0 a loss."""

    def __init__(self, game, parent=None):
        self.game, self.parent, self.children = game, parent, {}
        self.untried = game.legal()
        self.visits, self.total = 0, 0.0

    def ucb_child(self, c):
        """UCB1 over the children: mean result plus c * sqrt(ln N / n)."""
        log_n = math.log(self.visits)
        return max(self.children.values(), key=lambda ch: ch.total / ch.visits + c * math.sqrt(log_n / ch.visits))


def iteration(root, c, rng):
    """One iteration: select down the tree, expand one new child, play out at random, back the result up."""
    node = root
    while not node.untried and node.children:  # selection: a bandit at every node
        node = node.ucb_child(c)
    if node.untried:  # expansion
        child = Node(node.game.play(node.untried.pop(rng.integers(len(node.untried)))), node)
        node.children[child.game.last if not child.game.gravity else child.game.last % child.game.cols] = child
        node = child
    winner = playout(node.game, rng)  # simulation
    while node is not None:  # backup: each node scores the result for the player who moved into it
        node.visits += 1
        node.total += 0.5 + 0.5 * winner * -node.game.player
        node = node.parent
    return winner


C = math.sqrt(2)  # UCB1's constant, as in chapter 1


def mcts(game, iterations, rng, c=C):
    """Search from game; play the most visited move. Returns the move and the root."""
    root = Node(game)
    for _ in range(iterations):
        iteration(root, c, rng)
    return max(root.children, key=lambda m: root.children[m].visits), root


def perfect(game, rng):
    """The solver as a player: a random move among the best."""
    values = move_values(game)
    best = [m for m, v in values.items() if v == max(values.values())]
    return best[rng.integers(len(best))]


def match(first, second, games, rng, game=None):
    """games games between two players, each moving first in half of them, at tic-tac-toe unless game is given.
    Returns the wins, draws and losses of first."""
    game, score = game or ConnectK(3, 3, 3), [0, 0, 0]
    for g in range(games):
        state, players = game, (first, second) if g % 2 == 0 else (second, first)
        while state.winner() is None:
            state = state.play(players[0 if state.player == 1 else 1](state, rng))
        mover_of_first = 1 if g % 2 == 0 else -1
        score[{mover_of_first: 0, 0: 1, -mover_of_first: 2}[state.winner()]] += 1
    return score


def board_positions(game, n, rng):
    """n positions of game after 2 to 9 random moves, still open, where not every move has the same value."""
    found = []
    while len(found) < n:
        state = game
        for _ in range(rng.integers(2, 10)):
            if state.winner() is not None:
                break
            state = state.play(rng.choice(state.legal()))
        if state.winner() is None and len(set(move_values(state).values())) > 1:
            found.append(state)
    return found


board, rng = ConnectK(4, 5, 4, gravity=True), np.random.default_rng(0)  # four in a row, 4 rows of 5 columns
print(f"value {solve(board)} for the first player; {table_size(board)} positions solved; "
      f"first moves {move_values(board)}")
positions = board_positions(board, 40, rng)
for n in (100, 1000):
    flat = error_rate(lambda g, n=n: flat_monte_carlo(g, n, rng)[0], positions)
    tree = error_rate(lambda g, n=n: mcts(g, n, rng)[0], positions)
    print(f"{n:4d} playouts: a worse move than the best in {flat:.0%} of 40 for flat Monte Carlo, {tree:.0%} for MCTS")
