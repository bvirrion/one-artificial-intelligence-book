import hashlib
import json
import math

import torch
from lab.data import DATA
from lab.model import TinyGPT
from lab.tokenizer import Tokenizer, train
from lab.trainer import evaluate, sample, split
from lab.trainer import train as fit

text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
merges_a = [tuple(p) for p in json.loads((DATA / "merges_512.json").read_text())]
merges_b = train(text[100_000:], 512)


def digest(merges):
    return hashlib.sha256(json.dumps(merges).encode()).hexdigest()[:12]


print(f"merges A {digest(merges_a)}, merges B {digest(merges_b)}, {len(set(merges_a) & set(merges_b))} pairs in common")
same = sum(a == b for a, b in zip(merges_a, merges_b, strict=True))
print(f"same pair at the same rank: {same}")

tokens_a = torch.tensor(Tokenizer(merges_a).encode(text))
tokens_b = torch.tensor(Tokenizer(merges_b).encode(text))
torch.manual_seed(1)
model = TinyGPT(512, d=64, block_size=32)
fit(model, tokens_a, steps=2000, log_every=1000)
_, val_a = split(tokens_a)
_, val_b = split(tokens_b)
print(f"tokens with A: loss {evaluate(model, val_a, 32)[0]:.3f}")
print(f"tokens with B: loss {evaluate(model, val_b, 32)[0]:.3f}")
print(f"a uniform guess: {math.log(512):.3f}")

print("A:", repr(sample(model, Tokenizer(merges_a), "The ", n=40)))
print("B:", repr(sample(model, Tokenizer(merges_b), "The ", n=40)))
