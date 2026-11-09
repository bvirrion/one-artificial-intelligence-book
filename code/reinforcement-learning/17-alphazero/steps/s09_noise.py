import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from lab.rl_games import ConnectK, move_values, solve
from lab.runcache import cached_run, fingerprint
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


def train(net, optimiser, examples, updates, rng, batch=64):
    """Minibatch steps on (z - v)^2 - pi . log p; weight decay in the optimiser plays c ||theta||^2.
    Returns the last minibatch's value and policy losses."""
    planes = torch.from_numpy(np.stack([e[0] for e in examples]))
    pis = torch.from_numpy(np.stack([e[1] for e in examples]))
    zs = torch.tensor([e[2] for e in examples])
    for _ in range(updates):
        i = torch.from_numpy(rng.integers(len(examples), size=batch))
        logits, v = net(planes[i])
        value_loss = ((zs[i] - v) ** 2).mean()
        policy_loss = -(pis[i] * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()
        optimiser.zero_grad()
        (value_loss + policy_loss).backward()
        optimiser.step()
    return value_loss.item(), policy_loss.item()


def raw_move(net, game):
    """The net alone: the legal move of highest prior, no search."""
    priors, _ = evaluate(net, game)
    return max(priors, key=priors.get)


def alphazero(seed, iterations=20, games=40, simulations=50, updates=200, window=5, log=print, **play):
    """The loop: self-play with the current net, train on the last `window` iterations' games, repeat. After each
    iteration, log the error of the raw net and of the net with search on the test positions."""
    torch.manual_seed(seed)
    net, rng, positions = PolicyValueNet(), np.random.default_rng(seed), test_positions(100)
    optimiser = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    buffer = []
    for it in range(1, iterations + 1):
        buffer.append([e for _ in range(games) for e in self_play(net, simulations, rng, **play)[0]])
        buffer = buffer[-window:]
        value_loss, policy_loss = train(net, optimiser, [e for b in buffer for e in b], updates, rng)
        raw = error_rate(lambda g: raw_move(net, g), positions)
        searched = error_rate(lambda g: best_move(search(g, lambda x: evaluate(net, x), simulations)), positions)
        log(it, value_loss, policy_loss, raw, searched)
    return net


def show(it, value_loss, policy_loss, raw, searched):
    print(f"iteration {it:2d}: losses {value_loss:.3f} {policy_loss:.3f}; wrong in {raw:.0%} raw, "
          f"{searched:.0%} with 50 simulations")



# The training runs: one seed of alphazero() is about 40 s, run once by runs/train.py and kept in the cache.
# The run sees this file's text above this line only, with one line changed if it is given a change.
HERE = Path(__file__).resolve().parents[1]
RUN, ABOVE = HERE / "runs" / "train.py", Path(__file__).read_text().split("\n# The training runs")[0]


def trained(seed, old="", new=""):
    """The net after alphazero(seed), and its log of (iteration, losses, raw error, searched error), from the cache."""
    stem = "rl17-" + fingerprint(ABOVE, RUN, HERE.parents[1] / "lab" / "rl_games.py", seed, old, new)
    cache = cached_run(stem, [sys.executable, str(RUN), __file__, stem, str(seed), old, new])
    net = PolicyValueNet()
    net.load_state_dict(torch.load(cache / f"{stem}.pt"))
    return net, json.loads((cache / f"{stem}.json").read_text())


def match(choose, games, rng):
    """games against the solver, who plays at random among its best moves; our side moves first in half of them.
    Returns (won, drawn, lost)."""
    tally = [0, 0, 0]
    for i in range(games):
        game, ours = ConnectK(3, 3, 3), 1 if i % 2 == 0 else -1
        while game.winner() is None:
            if game.player == ours:
                game = game.play(choose(game))
            else:
                values = {m: -solve(game.play(m)) for m in game.legal()}
                best = [m for m, v in values.items() if v == max(values.values())]
                game = game.play(int(rng.choice(best)))
        tally[{ours: 0, 0: 1}.get(game.winner(), 2)] += 1
    return tuple(tally)


def improvement(net, game, simulations):
    """The solver's expected value of a move drawn from the prior, and from the visits after the search."""
    values = {m: -solve(game.play(m)) for m in game.legal()}
    priors, _ = evaluate(net, game)
    root = search(game, lambda x: evaluate(net, x), simulations)
    n = sum(ch.visits for ch in root.children.values())
    return (sum(priors[m] * v for m, v in values.items()),
            sum(root.children[m].visits / n * v for m, v in values.items()))


positions, rng = test_positions(100), np.random.default_rng(1)
DEFAULT = "alpha=0.5, epsilon=0.25, sampled=3"
for label, epsilon, sampled in (("noise and sampling", 0.25, 3), ("no noise", 0.0, 3), ("no sampling", 0.25, 0),
                                ("neither", 0.0, 0)):
    change = f"alpha=0.5, epsilon={epsilon}, sampled={sampled}"
    net, log = trained(0, DEFAULT, change) if change != DEFAULT else trained(0)
    finals = [self_play(net, 50, rng, 0.5, epsilon, sampled)[1] for _ in range(40)]
    print(f"{label:18s}: final positions of 40 games, {len({f.board for f in finals}):2d} distinct; "
          f"wrong in {log[-1][3]:.0%} raw, {log[-1][4]:.0%} with search")
