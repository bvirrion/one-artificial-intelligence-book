"""Exercise 5: hold out pages instead of sites, and compare the trigram's validation loss."""
import numpy as np
from _step import run
from lab.baseline import ngram_val_loss

RULES = {"site": None,
         "page": ('return hashlib.sha256(url.split("/")[2].encode()).digest()[0] < 26',
                  'return hashlib.sha256(url.encode()).digest()[0] < 26')}
for name, change in RULES.items():
    ns = run("s08_shards.py", replace=[change] if change else ())
    train, val = (np.fromfile(ns["OUT"] / f"{s}.bin", dtype=np.uint16).tolist() for s in ("train", "val"))
    print(f"held out by {name}: {len(val)} val tokens, trigram {ngram_val_loss(train, 3, 528, val=val):.3f}")
