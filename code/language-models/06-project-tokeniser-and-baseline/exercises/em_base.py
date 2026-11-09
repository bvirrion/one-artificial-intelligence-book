"""Exercise 5: mixture weights as the corpus grows. What does a fixed weight do at order 5?"""
import numpy as np
from lab.baseline import _counts, fit_weights
from lab.corpus import load_corpus, load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer

tok = Tokenizer.load(DATA / "merges_512.json")
sample = np.array(tok.encode(load_text("sample")))
corpus = load_corpus("base")
train = np.asarray(corpus.train)
val = np.asarray(corpus.val)
for name, tokens in (("sample", sample[: int(0.9 * len(sample))]), ("base", train)):
    print(name, "weights for orders 1..5:", np.round(fit_weights(tokens, 5, 528), 3))
for m in (2, 3, 4, 5, 6):
    gram, context = _counts(train, val, m, 528)
    unseen = f"context never seen {np.mean(context == 0):.3f}"
    print(f"order {m}: {unseen}; next token never seen after it {np.mean(gram == 0):.3f}")
