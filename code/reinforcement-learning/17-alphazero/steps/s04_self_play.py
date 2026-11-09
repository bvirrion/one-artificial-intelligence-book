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


def search(game, evaluate_leaf, simulations, c=1.5, noise=None):
    """Run the simulations from game; return the root, whose children's visits are the search's answer.
    With noise = (alpha, epsilon, rng), the root's priors become (1 - epsilon) P + epsilon Dirichlet(alpha)."""
    root = Node(game)
    simulate(root, evaluate_leaf, c)  # the first simulation expands the root
    if noise is not None and root.children:
        alpha, epsilon, rng = noise
        for child, eta in zip(root.children.values(), rng.dirichlet([alpha] * len(root.children)), strict=True):
            child.prior = (1 - epsilon) * child.prior + epsilon * eta
    for _ in range(simulations - 1):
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


def self_play(net, simulations, rng, alpha=0.5, epsilon=0.25, sampled=3):
    """One game of the net against itself. Each move: a search with noise at the root; the first `sampled` moves
    are drawn in proportion to the visits, the rest are the most visited. Returns (planes, pi, z) per position, z the
    result for the player who was to move there, and the final position."""
    game, history = ConnectK(3, 3, 3), []
    while game.winner() is None:
        root = search(game, lambda g: evaluate(net, g), simulations, noise=(alpha, epsilon, rng))
        moves = list(root.children)
        visits = np.array([root.children[m].visits for m in moves], dtype=np.float32)
        pi = np.zeros(game.rows * game.cols, dtype=np.float32)
        pi[moves] = visits / visits.sum()
        move = rng.choice(moves, p=visits / visits.sum()) if len(history) < sampled else moves[visits.argmax()]
        history.append((game.encode(), pi, game.player))
        game = game.play(int(move))
    w = game.winner()
    return [(planes, pi, float(w * player)) for planes, pi, player in history], game


torch.manual_seed(0)
net, rng = PolicyValueNet(), np.random.default_rng(0)
games = [self_play(net, 25, rng) for _ in range(20)]
results = [final.winner() for _, final in games]
print(f"20 games of the random net against itself: X won {results.count(1)}, O {results.count(-1)}, "
      f"drawn {results.count(0)}")
examples, final = next(g for g in games if g[1].winner() != 0)
print("the first decisive one:")
print(final)
for planes, pi, z in examples:
    print(f"{'X' if planes.sum() % 2 == 0 else 'O'} to move; search policy "
          + " ".join(f"{x:.2f}" for x in pi) + f"; z {z:+.0f}")
