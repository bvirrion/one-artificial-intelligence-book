"""Exercise 6: is the chosen back-off near the best on validation? A grid on the sample."""
import numpy as np
from lab.baseline import backoff_val_loss, fit_backoff
from lab.corpus import load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer
from lab.trainer import split

tok = Tokenizer.load(DATA / "merges_512.json")
tokens = np.array(tok.encode(load_text("sample")))
train = np.asarray(split(tokens)[0])
print("chosen on the fitting split:", fit_backoff(train, 512))
print("n     " + " ".join(f"{a:6d}" for a in (1, 3, 10, 30, 100, 300)))
for n in (2, 3, 4, 5, 6):
    losses = [backoff_val_loss(tokens, n, 512, float(a)) for a in (1, 3, 10, 30, 100, 300)]
    print(f"{n}     " + " ".join(f"{loss:6.3f}" for loss in losses))
