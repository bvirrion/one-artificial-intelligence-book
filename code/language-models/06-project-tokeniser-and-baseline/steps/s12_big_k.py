import math

import numpy as np
from lab.baseline import ngram_val_loss
from lab.corpus import load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer

tok = Tokenizer.load(DATA / "merges_512.json")
tokens = np.array(tok.encode(load_text("sample")))
print(f"uniform {math.log(512):.3f}")
for k in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
    print(f"k = {k:7}: bigram {ngram_val_loss(tokens, 2, 512, weights=[0.0, 1.0], k=k):.3f}")
