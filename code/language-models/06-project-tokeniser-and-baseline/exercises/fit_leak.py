"""Exercise 7: a mutant that passes all four acceptance tests. Mixture weights fitted on validation, not on train."""
import numpy as np
from lab.baseline import _mixture, fit_weights
from lab.corpus import load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer
from lab.trainer import split

tok = Tokenizer.load(DATA / "merges_512.json")
train, val = map(np.asarray, split(np.array(tok.encode(load_text("sample")))))
for n in (3, 5):
    p = _mixture(train, val, n, 512, 0.1)
    honest = np.array(fit_weights(train, n, 512))
    leaked = np.full(n, 1 / n)
    for _ in range(30):
        leaked = (p * leaked / (p * leaked).sum(axis=1, keepdims=True)).mean(axis=0)
    print(f"order {n}: honest weights {np.round(honest, 3)}, loss {-np.log(p @ honest).mean():.4f}")
    print(f"order {n}: fitted on val   {np.round(leaked, 3)}, loss {-np.log(p @ leaked).mean():.4f}")
