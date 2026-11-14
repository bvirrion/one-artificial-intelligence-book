"""Exercise 5: how often a one-digit typo in a printed mean is caught by the granularity
check, for each task of the fictional paper, over every count and every changed digit."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from paper import TABLE  # noqa: E402
from paperchecks import counts  # noqa: E402

for task, (items, seeds, *_) in TABLE.items():
    total = items * seeds
    caught = tried = 0
    for k in range(int(0.9 * total), total + 1):  # true counts from 90% up
        text = f"{100 * k / total:.2f}"
        for i, ch in enumerate(text):
            if not ch.isdigit():
                continue
            for d in "0123456789":
                if d != ch and (typo := float(text[:i] + d + text[i + 1:])) <= 100:
                    tried += 1
                    caught += not counts(typo, items, seeds)
    print(f"{task:<9}{items} x {seeds}: {100 * caught / tried:5.1f}% of {tried} typos caught")
