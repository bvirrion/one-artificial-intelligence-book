"""Exercise 3: what the prior does. Train with the true share of spam, then with a prior of one half."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import math  # noqa: E402

import numpy as np  # noqa: E402
from s05_numbers import setup  # noqa: E402
from s08_logs import score_log  # noqa: E402

model, test_messages, test_labels = setup()
spam = np.array([label == "spam" for label in test_labels])
print(f"prior of spam learned from training: {model['prior']['spam']:.4f}")
for prior in (model["prior"]["spam"], 0.5):
    shift = math.log(prior / (1 - prior)) - math.log(model["prior"]["spam"] / model["prior"]["ham"])
    flagged = np.array([score_log(model, m)["spam"] - score_log(model, m)["ham"] + shift > 0 for m in test_messages])
    print(f"prior {prior:.4f}: lost {(flagged & ~spam).sum()}, let through {(~flagged & spam).sum()}, "
          f"accuracy {np.mean(flagged == spam):.4f}")
