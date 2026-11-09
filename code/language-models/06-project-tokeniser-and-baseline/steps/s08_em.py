import numpy as np
from lab.baseline import _fitting_split, _mixture, fit_weights, ngram_val_loss
from lab.corpus import load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer

tok = Tokenizer.load(DATA / "merges_512.json")
tokens = np.array(tok.encode(load_text("sample")))
counted, scored = _fitting_split(tokens[: int(0.9 * len(tokens))])
n = 4
p = _mixture(counted, scored, n, 512, 0.1)
print(f"{len(counted)} tokens counted, {len(scored)} to fit on, one column per order: {p.shape}")
weights = np.full(n, 1 / n)
for step in range(12):
    mixed = p @ weights
    responsibility = p * weights / mixed[:, None]
    weights = responsibility.mean(axis=0)
    if step in (0, 1, 2, 5, 11):
        print(f"round {step:2d}: fit loss {-np.log(mixed).mean():.4f}, weights {np.round(weights, 3)}")
lab = fit_weights(tokens[: int(0.9 * len(tokens))], 4, 512)
print("the lab's fit, 30 rounds:", np.round(lab, 3))
print(f"on validation: {ngram_val_loss(tokens, 4, 512, weights=lab):.3f}")
