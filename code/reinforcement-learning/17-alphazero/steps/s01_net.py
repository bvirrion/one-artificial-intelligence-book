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


torch.manual_seed(0)
net = PolicyValueNet()
game = ConnectK(3, 3, 3).play(4).play(0).play(8)
print(game)
print("planes:", game.encode().shape, "; for O to move, plane 0 is O's stones:", game.encode()[0].astype(int).tolist())
logits, value = net(torch.from_numpy(game.encode())[None])
print("logits:", tuple(logits.shape), " value:", tuple(value.shape))
priors, v = evaluate(net, game)
print("priors:", {m: round(float(p), 3) for m, p in priors.items()}, f"sum {sum(priors.values()):.3f}; value {v:+.3f}")
print("parameters:", sum(p.numel() for p in net.parameters()))
