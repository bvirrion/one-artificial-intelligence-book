import math

import torch
from lab.rl_games import ConnectK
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



torch.manual_seed(0)
net = PolicyValueNet()
game = ConnectK(3, 3, 3).play(4).play(0).play(8)
root = Node(game)
for i in range(1, 9):
    simulate(root, lambda g: evaluate(net, g), c=1.5)
    print(f"simulation {i}: " + " ".join(f"{m}:N{ch.visits},Q{ch.q():+.2f}" for m, ch in root.children.items()))
root = search(game, lambda g: evaluate(net, g), 200)
print("200 simulations, random net:", {m: ch.visits for m, ch in root.children.items()},
      "priors", {m: round(float(ch.prior), 2) for m, ch in root.children.items()})
