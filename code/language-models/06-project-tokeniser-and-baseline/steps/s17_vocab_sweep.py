import math

import numpy as np
from lab.baseline import score_ladder
from lab.corpus import load_text
from lab.tokenizer import Tokenizer, train
from lab.trainer import split

text = load_text("sample")
merges = train(text, 1024)
print("n_v   tokens/char of val  best nats/token  best bits/char")
for size in (256, 512, 1024):
    tok = Tokenizer(merges[: size - 256])
    tokens = np.array(tok.encode(text))
    _, val = split(tokens)
    per_char = len(val) / len(tok.decode(val.tolist()))
    best = score_ladder(tokens, size)["best"]
    print(f"{size:4d} {per_char:19.3f} {best:16.3f} {best * per_char / math.log(2):15.3f}")
