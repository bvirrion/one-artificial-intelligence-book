import math

import torch
from lab.data import DATA
from torch import nn
from torch.nn import functional as F

text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
chars = sorted(set(text))
index = {c: i for i, c in enumerate(chars)}
data = torch.tensor([index[c] for c in text])


class CharModel(nn.Module):
    """Embedding, a recurrent layer, and a linear layer to one score per character."""

    def __init__(self, vocab, hidden=128, cell=nn.RNN):
        super().__init__()
        self.embed = nn.Embedding(vocab, 32)
        self.rnn = cell(32, hidden, batch_first=True)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, ids, state=None):
        out, state = self.rnn(self.embed(ids), state)
        return self.head(out), state


def batch(g, length=64, size=32):
    """Random windows of the text, and the same windows shifted by one character."""
    starts = torch.randint(0, len(data) - length - 1, (size,), generator=g)
    windows = torch.stack([data[s:s + length + 1] for s in starts])
    return windows[:, :-1], windows[:, 1:]


def train(model, steps=1500, lr=3.0, seed=0, report=300):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    norms = []
    for step in range(steps + 1):
        x, y = batch(g)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        if step % report == 0:
            print(f"step {step:5d}  loss {loss.item():.3f}")
        if step == steps:
            return norms
        opt.zero_grad()
        loss.backward()
        grads = [p.grad.flatten() for p in model.parameters()]
        norms.append(torch.cat(grads).norm().item())
        opt.step()


def sample(model, prompt, n=100, seed=0):
    """Feed the prompt, then draw one character at a time from the model's distribution."""
    g = torch.Generator().manual_seed(seed)
    ids, state, out = torch.tensor([[index[c] for c in prompt]]), None, prompt
    with torch.no_grad():
        for _ in range(n):
            logits, state = model(ids, state)
            ids = torch.multinomial(F.softmax(logits[0, -1], dim=0), 1, generator=g)[None]
            out += chars[ids.item()]
    return out


torch.manual_seed(0)
model = CharModel(len(chars))
print(f"{len(chars)} characters, ln {len(chars)} = {math.log(len(chars)):.3f}")
norms = sorted(train(model))
print(f"gradient norm: median {norms[len(norms) // 2]:.2f}, largest five "
      + " ".join(f"{v:.0e}" for v in norms[-5:]))
