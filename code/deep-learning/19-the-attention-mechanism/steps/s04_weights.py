import torch
from torch import nn
from torch.nn import functional as F

SYMBOLS, START = 10, 10  # symbols 0-9; id 10 tells the decoder to start


def reversal_batch(length, size, g):
    """Generated sequences of random symbols; the target is the same sequence reversed."""
    source = torch.randint(0, SYMBOLS, (size, length), generator=g)
    return source, source.flip(1)


class Translator(nn.Module):
    """The same, and every decoder step also reads a weighted mean of the encoder's states."""

    def __init__(self, d=64):
        super().__init__()
        self.embed = nn.Embedding(SYMBOLS + 1, d)
        self.encoder = nn.GRU(d, d, batch_first=True)
        self.decoder = nn.GRUCell(d, d)
        self.head = nn.Linear(2 * d, SYMBOLS)  # the state and the context

    def step(self, token, h, states):
        h = self.decoder(self.embed(token), h)
        scores = torch.einsum("bd,btd->bt", h, states)  # the state against every position
        weights = torch.softmax(scores, dim=1)
        context = torch.einsum("bt,btd->bd", weights, states)
        self.seen.append(weights)  # kept to be printed
        return self.head(torch.cat([h, context], dim=1)), h

    def forward(self, source, target=None):
        """Teacher forcing if target is given; otherwise each step reads the last guess."""
        states, h = self.encoder(self.embed(source))
        self.seen = []
        h = h[0]
        token = torch.full((len(source),), START)
        logits = []
        for t in range(source.shape[1]):
            out, h = self.step(token, h, states)
            logits.append(out)
            token = target[:, t] if target is not None else out.argmax(1)
        return torch.stack(logits, 1)


def run(length, make=Translator, steps=1200, seed=0):
    """Adam on fresh batches of 64, then exact-sequence accuracy on 1,000 new ones."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = make()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        source, target = reversal_batch(length, 64, g)
        logits = model(source, target)
        loss = F.cross_entropy(logits.reshape(-1, SYMBOLS), target.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    source, target = reversal_batch(length, 1000, g)
    with torch.no_grad():
        guess = model(source).argmax(2)
    right = (guess == target).float()
    return right.min(1).values.mean().item(), right.mean().item(), model


whole, symbols, model = run(16)
source, _ = reversal_batch(16, 1, torch.Generator().manual_seed(1))
with torch.no_grad():
    guess = model(source).argmax(2)
weights = torch.stack(model.seen, 1)[0]  # (output step, source position)
print("source:", source[0].tolist())
print("output:", guess[0].tolist())
print("position with the largest weight, at each output step:", weights.argmax(1).tolist())
print("weights x 100, one row per output step, one column per source position:")
for row in weights.tolist():
    print(" ".join(f"{100 * w:3.0f}" for w in row))
