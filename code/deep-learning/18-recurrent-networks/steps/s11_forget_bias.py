import torch
from torch import nn
from torch.nn import functional as F

VALUES, NOISE, GO = 8, 8, 16  # ids 0-7 are values, 8-15 noise, 16 says "answer now"


def delay_batch(lag, size, g):
    """Generated sequences: a value, lag - 1 noise symbols, GO. The target is the value."""
    value = torch.randint(0, VALUES, (size,), generator=g)
    noise = torch.randint(VALUES, VALUES + NOISE, (size, lag - 1), generator=g)
    go = torch.full((size, 1), GO)
    return torch.cat([value[:, None], noise, go], dim=1), value


class DelayModel(nn.Module):
    def __init__(self, cell=nn.RNN, hidden=64):
        super().__init__()
        self.embed = nn.Embedding(VALUES + NOISE + 1, 16)
        self.rnn = cell(16, hidden, batch_first=True)
        self.head = nn.Linear(hidden, VALUES)

    def forward(self, ids):
        out, _ = self.rnn(self.embed(ids))
        return self.head(out[:, -1])  # read the answer at the GO step


def run(cell, lag, seed=0, steps=1000, make=None):
    """Train on fresh batches of 64, then the accuracy on 1,000 new sequences."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = (make or DelayModel)(cell)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        x, y = delay_batch(lag, 64, g)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    x, y = delay_batch(lag, 1000, g)
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()


def gate_bias(value, cell):
    """A DelayModel whose gate that keeps memory starts with its bias at value."""
    model = DelayModel(cell)
    keep = slice(64, 128)  # LSTM gates i, f, g, o: f; GRU gates r, z, n: z
    with torch.no_grad():
        for bias in (model.rnn.bias_ih_l0, model.rnn.bias_hh_l0):
            bias[keep] = value / 2  # the two biases add up
    return model


for value in (0.0, 1.0, 2.0, 4.0):
    make = lambda c, v=value: gate_bias(v, c)  # noqa: E731
    scores = " ".join(f"{run(nn.LSTM, 100, seed, make=make):.3f}" for seed in range(3))
    print(f"LSTM, forget bias {value}: lag 100: accuracy over three seeds {scores}")
