import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from lab.rl_games import ConnectK, move_values, solve
from lab.runcache import cached_run, fingerprint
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


def train(net, optimiser, examples, updates, rng, batch=64):
    """Minibatch steps on (z - v)^2 - pi . log p. Returns the last minibatch's value and policy losses."""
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


def alphazero(seed, iterations=40, games=60, simulations=50, updates=200, window=5, log=print, **play):
    """The loop of chapter 17 on this board. After each iteration, log the losses and the raw net's move accuracy on
    both sets; every fifth, also the net with search: its accuracy on strong play and its record against the solver."""
    torch.manual_seed(seed)
    net, rng = PolicyValueNet(), np.random.default_rng(seed)
    solve(board())
    sets = {"random": positions(200, False, 1), "strong": positions(200, True, 2)}
    optimiser = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    buffer = []
    for it in range(1, iterations + 1):
        buffer.append([e for _ in range(games) for e in self_play(net, simulations, rng, **play)[0]])
        buffer = buffer[-window:]
        losses = train(net, optimiser, [e for b in buffer for e in b], updates, rng)
        row = [it, *losses, *(accuracy(lambda g: raw_move(net, g), s) for s in sets.values())]
        if it % 5 == 0:
            def choose(g):
                return best_move(search(g, lambda x: evaluate(net, x), simulations))
            row += [accuracy(choose, sets["strong"]), *match(choose, 40, np.random.default_rng(0))]
        log(*row)
    return net



# The training runs: one seed of alphazero() takes minutes, run once by runs/train.py and kept in the cache.
# The run sees this file's text above this line only, with one line changed if it is given a change.
HERE = Path(__file__).resolve().parents[1]
RUN, ABOVE = HERE / "runs" / "train.py", Path(__file__).read_text().split("\n# The training runs")[0]


def trained(seed, old="", new=""):
    """The net after alphazero(seed), and its log, from the cache."""
    stem = "rl19-" + fingerprint(ABOVE, RUN, HERE.parents[1] / "lab" / "rl_games.py", seed, old, new)
    cache = cached_run(stem, [sys.executable, str(RUN), __file__, stem, str(seed), old, new])
    net = PolicyValueNet()
    net.load_state_dict(torch.load(cache / f"{stem}.pt"))
    return net, json.loads((cache / f"{stem}.json").read_text())


def searcher(net, simulations=50):
    return lambda g: best_move(search(g, lambda x: evaluate(net, x), simulations))


SIGN = ("float(w * player)) for planes", "float(-w * player)) for planes")  # z from the wrong player's view
NOISE = ("rng, alpha=1.0, epsilon=0.25, sampled=4):", "rng, alpha=1.0, epsilon=0.0, sampled=4):")  # no root noise
SEARCH = ("games=60, simulations=50,", "games=60, simulations=2,")  # one simulation past the root's expansion


def stopped(at):
    """The change that stops the same run at iteration `at`."""
    return "seed, iterations=40, games=60,", f"seed, iterations={at}, games=60,"


def arena(choose, other, games, rng):
    """games of one player against another from random two-move openings, each opening played twice with the sides
    swapped. Returns (won, drawn, lost) for the first player."""
    tally = [0, 0, 0]
    for i in range(games):
        if i % 2 == 0:
            opening = board().play(int(rng.integers(5)))
            opening = opening.play(int(rng.choice(opening.legal())))
        game, ours = opening, 1 if i % 2 == 0 else -1
        while game.winner() is None:
            game = game.play(choose(game) if game.player == ours else other(game))
        tally[{ours: 0, 0: 1}.get(game.winner(), 2)] += 1
    return tuple(tally)


SIGNATURE = "def alphazero(seed, iterations=40, games=60, simulations=50, updates=200, window=5, log=print, **play):"


def budget(simulations, games):
    """The same signature with another split of the self-play budget between games and simulations."""
    return SIGNATURE, SIGNATURE.replace("games=60, simulations=50", f"games={games}, simulations={simulations}")


class Batcher:
    """Leaf evaluations from several game threads, run through the net together, `size` at a time. A request waits
    for its batch to fill; with a timeout, a partial batch runs once the wait expires."""

    def __init__(self, net, size, timeout=None):
        self.net, self.size, self.timeout = net, size, timeout
        self.lock, self.pending, self.batches = threading.Lock(), [], []

    def evaluate(self, game):
        done, slot = threading.Event(), {}
        with self.lock:
            self.pending.append((game, done, slot))
            if len(self.pending) == self.size:
                self.run()
        if not done.wait(self.timeout):
            with self.lock:
                if not done.is_set():
                    self.run()
        done.wait()
        return slot["out"]

    @torch.no_grad()
    def run(self):
        batch, self.pending = self.pending, []
        logits, values = self.net(torch.from_numpy(np.stack([g.encode() for g, _, _ in batch])))
        for (g, done, slot), row, v in zip(batch, logits, values, strict=True):
            moves = g.legal()
            slot["out"] = dict(zip(moves, torch.softmax(row[moves], 0).numpy(), strict=True)), float(v)
            done.set()
        self.batches.append(len(batch))


def workers(net, batcher, threads, games, limit):
    """threads game threads, each playing `games` games of self-play through the batcher. Returns the games finished
    and the threads still alive after `limit` seconds: a bound on the wait, so that a hang ends."""
    finished = []

    def play(seed):
        rng = np.random.default_rng(seed)
        for _ in range(games):
            game, root = board(), None
            while game.winner() is None:
                root = search(game, batcher.evaluate, 50, noise=(1.0, 0.25, rng))
                game = game.play(best_move(root))
            finished.append(game)
    pool = [threading.Thread(target=play, args=(i,), daemon=True) for i in range(threads)]
    for t in pool:
        t.start()
    deadline = time.monotonic() + limit
    for t in pool:
        t.join(max(0.0, deadline - time.monotonic()))
    return len(finished), sum(t.is_alive() for t in pool)


torch.manual_seed(0)
net = PolicyValueNet()
for label, size, timeout in (("one thread, batch 1", 1, None), ("4 threads, batch 4, no timeout", 4, None),
                             ("4 threads, batch 4, 5 ms timeout", 4, 0.005)):
    batcher, start = Batcher(net, size, timeout), time.monotonic()
    threads = 1 if size == 1 else 4
    done, alive = workers(net, batcher, threads, 16 // threads, limit=10)
    sizes = np.array(batcher.batches)
    print(f"{label:32s}: {done:2d} of 16 games in {time.monotonic() - start:4.1f} s; {alive} threads still waiting; "
          f"{len(sizes):5d} batches, {sizes.mean():.2f} positions each")
