import numpy as np
from lab.baseline import ngram_val_loss
from lab.corpus import load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer

tok = Tokenizer.load(DATA / "merges_512.json")
tokens = np.array(tok.encode(load_text("sample")))
print("n  a single order, add-k with k = 0.1")
for n in range(1, 6):
    w = [0.0] * (n - 1) + [1.0]
    print(f"{n}  {ngram_val_loss(tokens, n, 512, weights=w):.3f}")
