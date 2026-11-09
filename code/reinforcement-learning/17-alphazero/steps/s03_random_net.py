import math

import numpy as np
import torch
from lab.rl_games import ConnectK, move_values
from torch import nn


class PolicyValueNet(nn.Module):
    """One body, two heads: logits over the board's cells for the player to move, and a value in [-1, 1] for them."""

    def __init__(self, rows=3, cols=3, hidden=64):
        super().__init__()
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(2 * rows * cols, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.policy = nn.Linear(hidden, rows * cols)
        self.value = nn.Sequential(nn.Linear(hidden, 1), nn.Tanh())

    def forward(self, planes):
        h = self.body(planes)
        return self.policy(h), self.value(h).squeeze(-1)


@torch.no_grad()
def evaluate(net, game):
    """Priors over the legal moves (a softmax over them alone) and the value, both for the player to move."""
    logits, value = net(torch.from_numpy(game.encode())[None])
    moves = game.legal()
    p = torch.softmax(logits[0, moves], dim=0).numpy()
    return dict(zip(moves, p, strict=True)), float(value[0])


class Node:
    """A position in the search tree. Its edges are its children, each with the prior P of the move into it, the
    visits N, and the total value W of the evaluations below it, scored for the player who made that move."""

    def __init__(self, game, prior=1.0):
        self.game, self.prior, self.children = game, prior, {}
        self.visits, self.total = 0, 0.0

    def q(self):
        return self.total / self.visits if self.visits else 0.0

    def puct_child(self, c):
        """PUCT: Q plus c * P * sqrt(N_parent) / (1 + N_child); an unvisited child has Q = 0."""
        root_n = math.sqrt(self.visits)
        return max(self.children.values(), key=lambda ch: ch.q() + c * ch.prior * root_n / (1 + ch.visits))


def simulate(root, evaluate_leaf, c):
    """One simulation: select by PUCT to a leaf, expand it with the evaluator's priors, back its value up."""
    node, path = root, [root]
    while node.children:
        node = node.puct_child(c)
        path.append(node)
    w = node.game.winner()
    if w is not None:
        value = -abs(w)  # for the player to move: the last move won, or a draw
    else:
        priors, value = evaluate_leaf(node.game)
        node.children = {m: Node(node.game.play(m), p) for m, p in priors.items()}
    for n in reversed(path):  # each node scores the value for the player who moved into it
        n.visits += 1
        n.total -= value
        value = -value


def search(game, evaluate_leaf, simulations, c=1.5):
    """Run the simulations from game; return the root, whose children's visits are the search's answer."""
    root = Node(game)
    for _ in range(simulations):
        simulate(root, evaluate_leaf, c)
    return root



def playout_evaluator(rng):
    """Chapter 16's leaf evaluation in this search's terms: uniform priors, and one random playout's result."""
    def evaluate_leaf(game):
        moves, g = game.legal(), game
        while (w := g.winner()) is None:
            g = g.play(rng.choice(g.legal()))
        return {m: 1 / len(moves) for m in moves}, w * game.player
    return evaluate_leaf


def best_move(root):
    return max(root.children, key=lambda m: root.children[m].visits)


def test_positions(n, seed=0):
    """n positions from random play, each with a choice that matters (chapter 16)."""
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
    return float(np.mean([move_values(g)[choose(g)] < max(move_values(g).values()) for g in positions]))


torch.manual_seed(0)
net, rng, positions = PolicyValueNet(), np.random.default_rng(0), test_positions(100)
for sims in (25, 100, 400):
    by_net = error_rate(lambda g, s=sims: best_move(search(g, lambda x: evaluate(net, x), s)), positions)
    by_playout = error_rate(lambda g, s=sims: best_move(search(g, playout_evaluator(rng), s)), positions)
    print(f"{sims:3d} simulations: a worse move than the best in {by_net:.0%} with the random net, "
          f"{by_playout:.0%} with playouts")
