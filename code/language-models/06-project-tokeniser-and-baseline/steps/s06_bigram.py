import math

import torch
from lab.corpus import load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer
from lab.trainer import bigram_val_loss, split

tok = Tokenizer.load(DATA / "merges_512.json")
tokens = torch.tensor(tok.encode(load_text("sample")))
train, val = split(tokens)


def bigram(train, val, n_v, k):
    counts = torch.zeros(n_v, n_v)
    counts.index_put_((train[:-1], train[1:]), torch.ones(len(train) - 1), accumulate=True)
    probs = (counts + k) / (counts.sum(dim=1, keepdim=True) + k * n_v)
    return -probs[val[:-1], val[1:]].log().mean().item()


ours = bigram(train, val, 512, 0.1)
print(f"by hand {ours:.3f}, the lab's {bigram_val_loss(tokens, 512):.3f}, uniform {math.log(512):.3f}")
for k in (1.0, 0.1, 0.01):
    print(f"k = {k}: {bigram(train, val, 512, k):.3f}")
