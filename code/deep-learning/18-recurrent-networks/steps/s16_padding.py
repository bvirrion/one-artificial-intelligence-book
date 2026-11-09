import re

import torch
from lab.data import DATA
from torch import nn
from torch.nn import functional as F

text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
chars = sorted(set(text))
PAD = len(chars)  # one more id, for "no character here"
index = {c: i for i, c in enumerate(chars)}
pieces = re.split(r"(?<=[.?!]) ", text.replace("\n", " "))  # split after . ? or !
sentences = [s for s in pieces if 20 <= len(s) <= 150]
train_set, test_set = sentences[:-300], sentences[-300:]


def padded(batch, length):
    """Sentences of different lengths in one tensor, PAD after the end of each."""
    ids = torch.full((len(batch), length + 1), PAD)
    for row, s in enumerate(batch):
        ids[row, :len(s)] = torch.tensor([index[c] for c in s])
    return ids[:, :-1], ids[:, 1:]


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(PAD + 1, 32)
        self.rnn = nn.GRU(32, 128, batch_first=True)
        self.head = nn.Linear(128, PAD + 1)

    def loss(self, x, y, masked):
        """Mean cross-entropy over every position, or over real characters only."""
        logits = self.head(self.rnn(self.embed(x))[0])
        return F.cross_entropy(logits.reshape(-1, PAD + 1), y.reshape(-1),
                               ignore_index=PAD if masked else -100)


def train(length, masked, steps=600, seed=0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = Model()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        rows = torch.randint(0, len(train_set), (32,), generator=g)
        loss = model.loss(*padded([train_set[r] for r in rows], length), masked)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        x, y = padded(test_set, length)
        return model.loss(x, y, masked).item(), model.loss(x, y, True).item()


for length in (151, 451):
    for masked in (False, True):
        reported, real = train(length, masked)
        kind = "masked  " if masked else "unmasked"
        print(f"padded to {length}, {kind}: loss as reported {reported:.3f},"
              f" on real characters only {real:.3f}")
