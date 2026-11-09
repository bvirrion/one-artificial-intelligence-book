"""Exercise 8: back-off on each domain of the base corpus, with that domain's text in the counts and without."""
import numpy as np
from lab.baseline import backoff_val_loss
from lab.corpus import load_corpus

corpus = load_corpus("base")
ids = np.asarray(corpus.train)
vals = np.asarray(corpus.val)
spans = corpus.domains
print("domain    tokens held  with its own text  without it")
for domain in ("math", "quant", "physics", "chemistry", "earth", "biology"):
    trains = [ids[s.start : s.end] for s in spans if s.split == "train" and s.domain != domain]
    held = [vals[s.start : s.end] for s in spans if s.split == "val" and s.domain == domain]
    v = np.concatenate(held)
    other = np.concatenate(trains)
    with_it = backoff_val_loss(ids, 6, 528, 100.0, val=v)
    print(f"{domain:10} {len(v):10d} {with_it:18.3f} {backoff_val_loss(other, 6, 528, 100.0, val=v):11.3f}")
