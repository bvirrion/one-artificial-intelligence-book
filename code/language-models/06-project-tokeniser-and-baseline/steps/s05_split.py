import numpy as np
import torch
from lab.corpus import load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer
from lab.trainer import bigram_val_loss, split

text = load_text("sample")
tok = Tokenizer.load(DATA / "merges_512.json")
tokens = torch.tensor(tok.encode(text))
train, val = split(tokens)
print(f"train {len(train)}, val {len(val)}: the first 90%, then the last 10%, no shuffling")
print(f"validation is {len(tok.decode(val.tolist()))} characters")
print(f"end of train:   {tok.decode(train[-40:].tolist())!r}")
print(f"start of val:   {tok.decode(val[:30].tolist())!r}")
print(f"bigram on that split: {bigram_val_loss(tokens, 512):.3f}")

array = tokens.numpy()
held = (np.arange(len(array)) * 100 // len(array)) % 10 == 9
counted, scored = array[~held], array[held]
counts = np.zeros((512, 512))
np.add.at(counts, (counted[:-1], counted[1:]), 1)
probs = (counts + 0.1) / (counts.sum(axis=1, keepdims=True) + 0.1 * 512)
loss = -np.log(probs[scored[:-1], scored[1:]]).mean()
print(f"bigram with every tenth block held out: {loss:.3f}")
