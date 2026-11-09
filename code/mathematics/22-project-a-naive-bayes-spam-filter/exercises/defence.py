"""Exercise 8: padding against two defences: clipped word weights, and each word counted once."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import math  # noqa: E402

import numpy as np  # noqa: E402
from s02_counts import tokens  # noqa: E402
from s05_numbers import setup  # noqa: E402

model, test_messages, test_labels = setup()
spam = [m for m, label in zip(test_messages, test_labels, strict=True) if label == "spam"]
ham = [m for m, label in zip(test_messages, test_labels, strict=True) if label == "ham"]
weight = {w: math.log(model["prob"]["spam"][w] / model["prob"]["ham"][w]) for w in model["vocab"]}
padding = sorted(weight, key=weight.get)[:5]
prior = math.log(model["prior"]["spam"] / model["prior"]["ham"])


def flag(text, clip=math.inf, once=False):
    words = [w for w in tokens(text) if w in model["vocab"]]
    words = list(dict.fromkeys(words)) if once else words
    return prior + sum(max(-clip, min(clip, weight[w])) for w in words) > 0


print(" defence            caught, no padding   caught, 10 padding words   lost")
for name, kw in (("none", {}), ("clip at 1", {"clip": 1.0}), ("each word once", {"once": True}),
                 ("both", {"clip": 1.0, "once": True})):
    rng = np.random.default_rng(8)
    padded = [m + " " + " ".join(rng.choice(padding, size=10)) for m in spam]
    print(f" {name:<17}  {np.mean([flag(m, **kw) for m in spam]):.4f}               "
          f"{np.mean([flag(m, **kw) for m in padded]):.4f}                     {sum(flag(m, **kw) for m in ham)}")
