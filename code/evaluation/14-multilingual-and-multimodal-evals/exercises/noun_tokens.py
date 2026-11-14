"""Exercise 4: tokens per held-out noun in each language, against the echo score."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from tongues import TEMPLATES, items, polyglot, render, replies  # noqa: E402
from words import WORDS  # noqa: E402

model, tok = polyglot()
test = [it for it in items(600, seed=7) if it[0] == "echo"]
print("lang  tokens per held-out noun  echo score")
rows = []
for lang in TEMPLATES:
    cost = np.mean([len(tok.encode(" " + w)) for w in WORDS[lang][39:]])
    tasks = [render(it, lang) for it in test]
    score = np.mean([r == t.answer for r, t in zip(replies(model, tok, tasks), tasks,
                                                     strict=True)])
    rows.append((cost, score))
    print(f"{lang}    {cost:24.2f}  {score:10.3f}")
print(f"correlation across the six languages: {np.corrcoef(*zip(*rows, strict=True))[0, 1]:+.2f}")
