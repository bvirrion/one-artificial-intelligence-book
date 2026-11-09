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


def clip(params, max_norm):
    """Scale all gradients together so that their joint norm is at most max_norm."""
    params = [p for p in params if p.grad is not None]
    total = torch.cat([p.grad.flatten() for p in params]).norm()
    if total > max_norm:
        for p in params:
            p.grad *= max_norm / total
    return total.item()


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
        norms.append(clip(model.parameters(), max_norm=1.0))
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

check = CharModel(len(chars))
x, y = batch(torch.Generator().manual_seed(1))
F.cross_entropy(check(x)[0].reshape(-1, len(chars)), y.reshape(-1)).backward()
saved = [p.grad.clone() for p in check.parameters()]
clip(check.parameters(), 0.1)
by_hand = [p.grad.clone() for p in check.parameters()]
for p, g in zip(check.parameters(), saved, strict=True):
    p.grad = g
torch.nn.utils.clip_grad_norm_(check.parameters(), 0.1)
pairs = zip(by_hand, check.parameters(), strict=True)
gap = max((a - p.grad).abs().max() for a, p in pairs)
print(f"by hand against clip_grad_norm_: {gap:.1e}")
