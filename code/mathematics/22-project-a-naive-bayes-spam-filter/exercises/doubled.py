"""Exercise 6: say everything twice. How do the posteriors change?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s05_numbers import setup  # noqa: E402
from s08_logs import score_log  # noqa: E402
from s11_posterior import posterior_spam  # noqa: E402

model, test_messages, test_labels = setup()
for name, texts in (("once", test_messages), ("twice", [m + " " + m for m in test_messages])):
    p = np.array([posterior_spam(model, m) for m in texts])
    print(f"{name}: posteriors below 0.01 or above 0.99: {np.mean((p < 0.01) | (p > 0.99)):.3f}")
m = test_messages[0]
odds = [score_log(model, t)["spam"] - score_log(model, t)["ham"] for t in (m, m + " " + m)]
prior = np.log(model["prior"]["spam"] / model["prior"]["ham"])
print(f"first test message: log-odds {odds[0]:.4f}, said twice {odds[1]:.4f}")
print(f"twice the log-odds minus the prior's: {2 * odds[0] - prior:.4f}")
