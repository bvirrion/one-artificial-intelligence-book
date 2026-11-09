import itertools

import torch
import torch.nn.functional as F
from torch import nn

V, T, D, DELAY = 16, 32, 32, 4  # copy the token 4 places back; one causal convolution reaches 2 back
OPS = ["skip", "conv", "pool"]


def copy_batch(g, n=64):
    """Random tokens, and as target at each position the token DELAY places earlier."""
    x = torch.randint(V, (n, T), generator=g)
    return x, torch.roll(x, DELAY, dims=1)


class Op(nn.Module):
    """One candidate operation on (B, T, D): the identity, a causal convolution of width 3, or a causal mean of 3."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.conv = nn.Conv1d(D, D, 3) if kind == "conv" else None

    def forward(self, x):
        if self.kind == "skip":
            return x
        padded = F.pad(x.transpose(1, 2), (2, 0))  # two positions of zeros on the left: nothing from the future
        out = self.conv(padded) if self.kind == "conv" else F.avg_pool1d(padded, 3, stride=1)
        return out.transpose(1, 2)


class Net(nn.Module):
    """Embedding, two edges in a row, head. Each edge is a mixture of OPS weighted by softmax(alpha), or one op."""

    def __init__(self, choice=None):
        super().__init__()
        self.embed, self.head = nn.Embedding(V, D), nn.Linear(D, V)
        kinds = [OPS, OPS] if choice is None else [[kind] for kind in choice]
        self.edges = nn.ModuleList(nn.ModuleList(Op(kind) for kind in edge) for edge in kinds)
        self.alpha = nn.Parameter(torch.zeros(2, len(OPS))) if choice is None else None

    def forward(self, ids):
        x = self.embed(ids)
        for e, ops in enumerate(self.edges):
            weights = self.alpha[e].softmax(0) if self.alpha is not None else torch.ones(1)
            x = sum(w * op(x) for w, op in zip(weights, ops, strict=True))
        return self.head(x)


def loss_of(net, x, y):
    return F.cross_entropy(net(x)[:, DELAY:].flatten(0, 1), y[:, DELAY:].flatten())


@torch.no_grad()
def accuracy(net, g):
    x, y = copy_batch(g, 512)
    return (net(x)[:, DELAY:].argmax(-1) == y[:, DELAY:]).float().mean().item()


def train(net, steps, seed, search=False):
    """Adam on the weights with training batches; with search, a second Adam on alpha with separate batches."""
    torch.manual_seed(seed)
    weights = [p for name, p in net.named_parameters() if name != "alpha"]
    opt_w = torch.optim.Adam(weights, lr=3e-3)
    opt_a = torch.optim.Adam([net.alpha], lr=3e-3) if search else None
    g_train, g_val = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 100)
    for step in range(steps):
        if search:  # first-order DARTS: alpha descends the validation loss at the current weights
            opt_a.zero_grad()
            loss_of(net, *copy_batch(g_val)).backward()
            opt_a.step()
        opt_w.zero_grad()
        loss_of(net, *copy_batch(g_train)).backward()
        opt_w.step()
        if search and (step + 1) in (100, 500, 1500):
            probs = "   ".join(" ".join(f"{p:.2f}" for p in net.alpha[e].softmax(0)) for e in range(2))
            print(f"step {step + 1:4}: edge 1 skip conv pool {probs.replace('   ', '   edge 2 ', 1)}")
    return net


torch.set_num_threads(1)
torch.manual_seed(0)
net = train(Net(), 1500, seed=1, search=True)
choice = [OPS[i] for i in net.alpha.argmax(1).tolist()]
print(f"DARTS picks {choice}")
print("every one of the 9 networks trained alone, accuracy on 512 fresh sequences:")
for choice in itertools.product(OPS, OPS):
    score = accuracy(train(Net(list(choice)), 1500, seed=2), torch.Generator().manual_seed(9))
    print(f"  {choice[0]:4} {choice[1]:4}  {score:.3f}")
