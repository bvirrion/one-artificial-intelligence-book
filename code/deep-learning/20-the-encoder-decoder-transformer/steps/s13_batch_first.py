import torch
from lab.toylang import LEMMA, PAD, SOURCE_VOCAB, SOURCE_WORDS, encode, make_pairs
from torch import nn
from torch.nn import functional as F

LENGTH = 9  # one clause of at most 7 words, with <s> and </s>
OTHER, ONE, SEVERAL = 0, 1, 2  # a tag per word: does its clause have one subject or several?


def tagged(pairs):
    """Source ids, a tag per word, and where the object's words are: they need the subject."""
    ids, tags, objects = [], [], []
    for source, _ in pairs:
        verb_at = next(i for i, w in enumerate(source) if w in LEMMA)
        number = SEVERAL if source[0] == "some" else ONE
        tags.append([OTHER] + [number] * len(source) + [OTHER] * (LENGTH - 1 - len(source)))
        objects.append([verb_at + 2 <= i <= len(source) for i in range(LENGTH)])  # +1 for <s>
        ids.append(encode(source, SOURCE_VOCAB, LENGTH))
    return torch.tensor(ids), torch.tensor(tags), torch.tensor(objects)


class Tagger(nn.Module):
    """Word and position vectors, two self-attention layers with residuals, a tag per word."""

    def __init__(self, d=32, heads=4, batch_first=True):
        super().__init__()
        self.embed = nn.Embedding(len(SOURCE_WORDS), d)
        self.position = nn.Embedding(LENGTH, d)  # a learned vector for each position
        self.layers = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=batch_first),
                                    nn.MultiheadAttention(d, heads, batch_first=batch_first)])
        self.head = nn.Linear(d, 3)

    def forward(self, ids, padding_mask=False):
        x = self.embed(ids) + self.position(torch.arange(ids.shape[1]))
        ignore = ids == PAD if padding_mask else None  # True where a key is IGNORED
        for attention in self.layers:
            x = x + attention(x, x, x, key_padding_mask=ignore, need_weights=False)[0]
        return self.head(x)


pairs = make_pairs(6000, seed=0, max_words=7, two_clauses=0)
train, test = tagged(pairs[:5000]), tagged(pairs[5000:])


def run(batch_first):
    """Train as before; mean loss of the first and last 100 steps; words right, object's."""
    torch.manual_seed(0)
    model = Tagger(batch_first=batch_first)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(1500):
        batch = torch.randint(5000, (64,), generator=g)
        logits = model(train[0][batch])
        loss = F.cross_entropy(logits.reshape(-1, 3), train[1][batch].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    with torch.no_grad():
        guess = model(test[0]).argmax(-1)
    right, words = guess == test[1], test[1] != OTHER
    first, last = sum(losses[:100]) / 100, sum(losses[-100:]) / 100
    return first, last, right[words].float().mean(), right[test[2]].float().mean()


for batch_first in (False, True):
    first, last, words, objects = run(batch_first)
    print(f"batch_first={batch_first}: loss {first:.3f} -> {last:.3f};", end=" ")
    print(f"words right {words:.3f}, the object's {objects:.3f}")
try:
    Tagger(batch_first=False)(test[0][:64], padding_mask=True)
except AssertionError as error:
    print(f"with a padding mask: AssertionError: {error}")
