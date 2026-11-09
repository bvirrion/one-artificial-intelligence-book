import math
import time

import numpy as np
import torch
from lab.rl_games import ConnectK, move_values
from torch import nn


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


class PolicyValueNet(nn.Module):
    """Chapter 17's network for this board: two planes of 4 x 5 in, a logit per column and a value out."""

    def __init__(self, rows=4, cols=5, hidden=128):
        super().__init__()
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(2 * rows * cols, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.policy = nn.Linear(hidden, cols)
        self.value = nn.Sequential(nn.Linear(hidden, 1), nn.Tanh())

    def forward(self, planes):
        h = self.body(planes)
        return self.policy(h), self.value(h).squeeze(-1)


@torch.no_grad()
def evaluate(net, game):
    """Priors over the legal columns (a softmax over them alone) and the value, both for the player to move."""
    logits, value = net(torch.from_numpy(game.encode())[None])
    moves = game.legal()
    p = torch.softmax(logits[0, moves], dim=0).numpy()
    return dict(zip(moves, p, strict=True)), float(value[0])


def raw_move(net, game):
    """The net alone: the legal column of highest prior, no search."""
    priors, _ = evaluate(net, game)
    return max(priors, key=priors.get)


class Node:
    """A position in the tree; its children carry the prior P of the move into them, the visits N and the total value
    W, scored for the player who made that move."""

    def __init__(self, game, prior=1.0):
        self.game, self.prior, self.children = game, prior, {}
        self.visits, self.total = 0, 0.0

    def q(self):
        return self.total / self.visits if self.visits else 0.0

    def puct_child(self, c):
        root_n = math.sqrt(self.visits)
        return max(self.children.values(), key=lambda ch: ch.q() + c * ch.prior * root_n / (1 + ch.visits))


def simulate(root, evaluate_leaf, c):
    node, path = root, [root]
    while node.children:
        node = node.puct_child(c)
        path.append(node)
    w = node.game.winner()
    if w is not None:
        value = -abs(w)
    else:
        priors, value = evaluate_leaf(node.game)
        node.children = {m: Node(node.game.play(m), p) for m, p in priors.items()}
    for n in reversed(path):
        n.visits += 1
        n.total -= value
        value = -value


def search(game, evaluate_leaf, simulations, c=1.5, noise=None):
    """Chapter 17's search: PUCT, with noise = (alpha, epsilon, rng) mixed into the root's priors."""
    root = Node(game)
    simulate(root, evaluate_leaf, c)
    if noise is not None and root.children:
        alpha, epsilon, rng = noise
        for child, eta in zip(root.children.values(), rng.dirichlet([alpha] * len(root.children)), strict=True):
            child.prior = (1 - epsilon) * child.prior + epsilon * eta
    for _ in range(simulations - 1):
        simulate(root, evaluate_leaf, c)
    return root


def playout_evaluator(rng):
    """Chapter 16's evaluation: uniform priors and one random playout's result."""
    def evaluate_leaf(game):
        moves, g = game.legal(), game
        while (w := g.winner()) is None:
            g = g.play(int(rng.choice(g.legal())))
        return {m: 1 / len(moves) for m in moves}, w * game.player
    return evaluate_leaf


def best_move(root):
    return max(root.children, key=lambda m: root.children[m].visits)


def self_play(net, simulations, rng, alpha=1.0, epsilon=0.25, sampled=4):
    """One game of the net against itself, as in chapter 17: noise at the root, the first `sampled` moves drawn in
    proportion to the visits. Returns (planes, pi, z) per position, z for the player who was to move, and the end."""
    game, history = board(), []
    while game.winner() is None:
        root = search(game, lambda g: evaluate(net, g), simulations, noise=(alpha, epsilon, rng))
        moves = list(root.children)
        visits = np.array([root.children[m].visits for m in moves], dtype=np.float32)
        pi = np.zeros(game.cols, dtype=np.float32)
        pi[moves] = visits / visits.sum()
        move = rng.choice(moves, p=visits / visits.sum()) if len(history) < sampled else moves[visits.argmax()]
        history.append((game.encode(), pi, game.player))
        game = game.play(int(move))
    w = game.winner()
    return [(planes, pi, float(w * player)) for planes, pi, player in history], game


torch.manual_seed(0)
net, rng = PolicyValueNet(), np.random.default_rng(0)
start = time.process_time()
games = [self_play(net, 50, rng) for _ in range(60)]
seconds = time.process_time() - start
ends = [g[1].winner() for g in games]
print(f"60 games of the random net at 50 simulations a move: first player won {ends.count(1)}, second "
      f"{ends.count(-1)}, drawn {ends.count(0)}; {sum(len(g[0]) for g in games)} positions, "
      f"{len({g[1].board for g in games})} distinct final boards; {seconds:.0f} s on one core")
