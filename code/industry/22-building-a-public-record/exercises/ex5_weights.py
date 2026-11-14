"""Exercise 5: weight the score's components differently (tests that pass count three points,
a seed two) and see whether the order of the projects changes."""
from collections import Counter

from common import step

s = step("s05_score.py")
W = [3, 1, 2, 1, 1]
plain = {c: sum(v) for c, v in s["score"].items()}
weighted = {c: sum(w * x for w, x in zip(W, v, strict=True)) for c, v in s["score"].items()}
print("plain:   ", ", ".join(f"{k} points {n}" for k, n in sorted(Counter(plain.values()).items(), reverse=True)))
print("weighted:", ", ".join(f"{k} points {n}" for k, n in sorted(Counter(weighted.values()).items(), reverse=True)))
low = min(weighted, key=weighted.get)
print(f"lowest weighted: {low} ({weighted[low]} of {sum(W)})")
pairs = [(a, b) for a in plain for b in plain if plain[a] > plain[b] and weighted[a] < weighted[b]]
print(f"pairs whose order the weights reverse: {len(pairs)}")
