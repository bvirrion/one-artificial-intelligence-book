"""Exercise 6: back-off (n=6, strength 100, counted on all the training text) against the base model, per domain."""
import torch
from lab.base_model import base_report
from lab.baseline import backoff_val_loss
from lab.corpus import load_corpus

corpus = load_corpus("base")
base = base_report("base")["val_by_domain"]
print("domain     back-off   base   base lead")
for domain in base:
    val = torch.cat([corpus.val[s.start : s.end] for s in corpus.domains if s.split == "val" and s.domain == domain])
    backoff = backoff_val_loss(corpus.train, 6, 528, 100, val=val)
    print(f"{domain:10s} {backoff:8.3f} {base[domain]:7.3f} {backoff - base[domain]:10.3f}")
