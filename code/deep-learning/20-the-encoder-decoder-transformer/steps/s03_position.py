import torch
from lab.attention import MultiHeadAttention
from lab.toylang import LEMMA, PAD, SOURCE_VOCAB, SOURCE_WORDS, encode, make_pairs
from torch import nn
from torch.nn import functional as F

LENGTH = 9  # one clause of at most 7 words, with <s> and </s>
OTHER, SUBJECT, OBJECT = 0, 1, 2  # a tag per word: the subject's noun, the object's, neither


def tagged(pairs):
    """Source ids and a tag per position: the subject's noun is the word before the verb."""
    ids, tags = [], []
    for source, _ in pairs:
        verb_at = next(i for i, w in enumerate(source) if w in LEMMA)
        tag = [OTHER] * LENGTH
        tag[verb_at] = SUBJECT  # position verb_at - 1, plus one for <s>
        tag[len(source)] = OBJECT  # the last word
        ids.append(encode(source, SOURCE_VOCAB, LENGTH))
        tags.append(tag)
    return torch.tensor(ids), torch.tensor(tags)


class Tagger(nn.Module):
    """Word and position vectors, two self-attention layers with residuals, a tag per word."""

    def __init__(self, d=32, heads=4):
        super().__init__()
        self.embed = nn.Embedding(len(SOURCE_WORDS), d)
        self.position = nn.Embedding(LENGTH, d)  # a learned vector for each position
        self.layers = nn.ModuleList(MultiHeadAttention(d, heads) for _ in range(2))
        self.head = nn.Linear(d, 3)

    def forward(self, ids):
        x = self.embed(ids) + self.position(torch.arange(ids.shape[1]))
        mask = (ids != PAD)[:, None, None, :]
        for attention in self.layers:
            x = x + attention(x, x, x, mask)[0]
        return self.head(x)


pairs = make_pairs(6000, seed=0, max_words=7, two_clauses=0)
train, test = tagged(pairs[:5000]), tagged(pairs[5000:])
torch.manual_seed(0)
model = Tagger()
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
g = torch.Generator().manual_seed(0)
for _ in range(1500):
    batch = torch.randint(5000, (64,), generator=g)
    logits = model(train[0][batch])
    loss = F.cross_entropy(logits.reshape(-1, 3), train[1][batch].reshape(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
with torch.no_grad():
    guess = model(test[0]).argmax(-1)
nouns = test[1] != OTHER
right = (guess == test[1]) | ~nouns
print(f"nouns tagged right: {(guess == test[1])[nouns].float().mean():.3f}")
differ = torch.tensor([(s[0] == "some") != ("some" in s[2:]) for s, _ in pairs[5000:]])
print(f"sentences with nouns of different numbers ({differ.float().mean():.2f}):", end=" ")
print(f"{right[differ].all(1).float().mean():.3f} tagged right;", end=" ")
print(f"the others: {right[~differ].all(1).float().mean():.3f}")
