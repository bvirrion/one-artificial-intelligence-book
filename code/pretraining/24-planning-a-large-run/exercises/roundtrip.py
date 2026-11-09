import numpy as np
from lab.chat import load_tokenizer
from lab.corpus import load_corpus

tok, ids = load_tokenizer(), load_corpus("base").train
rng = np.random.default_rng(0)


def survive(window):
    again = tok.encode(tok.decode(window))
    return np.mean([a == b for a, b in zip(window, again, strict=False)])


starts = rng.integers(0, len(ids) - 4096, 20)
print(f"windows from the corpus at random offsets: {np.mean([survive(ids[s:s + 4096].tolist()) for s in starts]):.1%}")
print(f"random ids below 512: {np.mean([survive(rng.integers(0, 512, 4096).tolist()) for _ in range(5)]):.1%}")
th = tok.encode(" the")
print(f"' the' is {th}; its bytes as ids {list(b' the')} decode to {tok.decode(list(b' the'))!r} "
      f"and come back as {tok.encode(tok.decode(list(b' the')))}")
