"""Exercise 2: keep the words never seen in training, smoothed, instead of skipping them."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s01_messages import make_messages  # noqa: E402
from s02_counts import count_words, tokens  # noqa: E402
from s04_split import pick, split  # noqa: E402
from s05_numbers import setup  # noqa: E402
from s08_logs import classify_log  # noqa: E402

model, test_messages, test_labels = setup()
messages, labels = make_messages()
tr, _ = split(len(messages))
counts = count_words(pick(messages, tr), pick(labels, tr))
total = {c: sum(counts[c].values()) for c in counts}
size = len(model["vocab"])
unseen = {c: 1 / (total[c] + size) for c in counts}
print(f"words in training: not spam {total['ham']}, spam {total['spam']}, vocabulary {size}")
print(f"each unseen word multiplies the odds of spam by {unseen['spam'] / unseen['ham']:.3f}")


def classify_keep(text):
    s = {c: math.log(model["prior"][c]) + sum(math.log(model["prob"][c].get(w, unseen[c])) for w in tokens(text))
         for c in ("ham", "spam")}
    return "spam" if s["spam"] > s["ham"] else "ham"


spam = np.array([label == "spam" for label in test_labels])
with_unseen = np.array([any(w not in model["vocab"] for w in tokens(m)) for m in test_messages])
for name, f in (("skip unseen", lambda m: classify_log(model, m)), ("keep unseen", classify_keep)):
    flagged = np.array([f(m) == "spam" for m in test_messages])
    print(f"{name}: lost {(flagged & ~spam).sum()}, let through {(~flagged & spam).sum()}")
print(f"test messages with an unseen word: {with_unseen.sum()}")
