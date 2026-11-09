import numpy as np
from lab.baseline import ngram_val_loss
from lab.corpus import load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer

tok = Tokenizer.load(DATA / "merges_512.json")
tokens = np.array(tok.encode(load_text("sample")))
cut = int(0.9 * len(tokens))
val = tokens[cut:]
print("n  counted on train  counted on everything")
for n in (2, 3, 4, 5):
    w = [0.0] * (n - 1) + [1.0]
    honest = ngram_val_loss(tokens, n, 512, weights=w)
    leaked = ngram_val_loss(np.concatenate([tokens, val]), n, 512, weights=w, val=val)
    print(f"{n}  {honest:16.3f} {leaked:22.3f}")
