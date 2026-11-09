"""Pad each test spam with words that are common in messages that are not spam."""
import numpy as np
from s05_numbers import setup
from s08_logs import classify_log

model, test_messages, test_labels = setup()
spam = [m for m, label in zip(test_messages, test_labels, strict=True) if label == "spam"]
ratio = {w: model["prob"]["ham"][w] / model["prob"]["spam"][w] for w in model["vocab"]}
padding = sorted(ratio, key=ratio.get, reverse=True)[:5]
print("padding words:", ", ".join(padding))
for k in (0, 1, 2, 5, 10, 20):
    rng = np.random.default_rng(14)
    padded = [m + " " + " ".join(rng.choice(padding, size=k)) for m in spam]
    print(f"{k:>3} padding words: caught {np.mean([classify_log(model, m) == 'spam' for m in padded]):.4f}")
