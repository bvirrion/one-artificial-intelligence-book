"""Exercise 6: what the blocklist words are doing in the biology pages, and what a shorter list would cost."""
import contextlib
import io
import re
from collections import Counter

from _step import run

with contextlib.redirect_stdout(io.StringIO()):
    ns = run("s11_blocklist.py")
truth, pages, blocklist = ns["truth"], ns["pages"], ns["BLOCKLIST"]
biology = [p for p in ns["prose"] if truth[p["url"]]["domain"] == "biology"]
junk = [p for p in pages if p["label"] in ("spam", "salad", "parked")]
contexts = Counter()
for p in biology:
    words = re.findall(r"[a-z]+", p["text"].lower())
    for i, w in enumerate(words):
        if w in blocklist:
            contexts[" ".join(words[max(0, i - 1):i + 2])] += 1
print("most frequent three-word contexts in the biology pages:")
for context, n in contexts.most_common(6):
    print(f"  {n:3d}  {context}")


def removed(group, words):
    return sum(bool(words & set(re.findall(r"[a-z]+", p["text"].lower()))) for p in group)


shorter = blocklist - {"drug", "drugs", "attack", "attacks"}
for name, words in (("full list", blocklist), ("without drug(s), attack(s)", shorter)):
    print(f"{name:<28} biology removed {removed(biology, words):3d} of {len(biology)}"
          f"   spam, salad, parked removed {removed(junk, words):3d} of {len(junk)}")
