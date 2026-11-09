import math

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


position, rng = ConnectK(3, 3, 3).play(4).play(0).play(8), np.random.default_rng(0)
move, root = mcts(position, 1000, rng)
for m, value in move_values(position).items():
    child = root.children[m]
    print(f"move {m}: solver {value:+d}; visits {child.visits:4d}, mean result {child.total / child.visits:.3f}")
print(f"MCTS plays {move}")
positions = test_positions(100)
for n in (10, 100, 1000):
    print(f"MCTS, {n:4d} iterations: a worse move than the best in "
          f"{error_rate(lambda g, n=n: mcts(g, n, rng)[0], positions):.0%} of 100")
