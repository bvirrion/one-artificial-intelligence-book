"""A learned grapheme-to-phoneme converter: a small GRU encoder-decoder trained on the
spellings of the training half of the lexicon, tested on the other half, against the two
rules."""

import torch
from lab import speech
from torch import nn

LETTERS = sorted(set("".join(speech.spell(w) for w in speech.LEXICON)))
PHON = ["<s>", "</s>"] + list(speech.PHONEMES)


class G2P(nn.Module):
    def __init__(self, d=48):
        super().__init__()
        self.inp, self.out_embed = nn.Embedding(len(LETTERS), d), nn.Embedding(len(PHON), d)
        self.enc, self.dec = nn.GRU(d, d, batch_first=True), nn.GRU(d, d, batch_first=True)
        self.out = nn.Linear(d, len(PHON))

    def forward(self, letters, phonemes):  # teacher forcing, one word
        _, h = self.enc(self.inp(letters)[None])
        return self.out(self.dec(self.out_embed(phonemes)[None], h)[0][0])

    def convert(self, word):
        x = torch.tensor([LETTERS.index(c) for c in word])
        with torch.no_grad():
            _, h = self.enc(self.inp(x)[None])
            p, out = 0, []
            for _ in range(12):
                y, h = self.dec(self.out_embed(torch.tensor([[p]])), h)
                p = int(self.out(y[0, -1]).argmax())
                if p == 1:
                    break
                out.append(PHON[p])
        return out


torch.manual_seed(0)
model, train = G2P(), speech.TRAIN_WORDS
opt = torch.optim.Adam(model.parameters(), 3e-3)
for _ in range(30):
    for i in torch.randperm(len(train)).tolist():
        w = train[i]
        x = torch.tensor([LETTERS.index(c) for c in speech.spell(w)])
        y = torch.tensor([0] + [PHON.index(p) for p in w] + [1])
        loss = nn.functional.cross_entropy(model(x, y[:-1]), y[1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
for name, words in (("training words", train), ("new words", speech.TEST_WORDS)):
    right = sum(model.convert(speech.spell(w)) == list(w) for w in words)
    print(f"learned g2p, {name}: {right} of {len(words)} right")
wrong = [w for w in speech.TEST_WORDS if model.convert(speech.spell(w)) != list(w)][:3]
for w in wrong:
    print(
        f"  {speech.spell(w)!r}: {''.join(model.convert(speech.spell(w)))!r}"
        f" for {''.join(w)!r}"
    )
