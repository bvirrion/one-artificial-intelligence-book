"""Exercise 4: the stories of s07 that fail. Which sentences fall outside the grammar, and how the inconsistent stories
break: two children, two animals, or none of one."""
from collections import Counter

from _step import run

ns = run("s07_stories.py", stop="print(f\"{len(set(stories))")
texts, judge, GRAMMAR, WORDS, re = ns["texts"], ns["judge"], ns["GRAMMAR"], ns["WORDS"], ns["re"]
sentences = [s for t in texts for s in re.split(r"(?<=[.!\"])\s+", t.strip()) if s]
bad = [s for s in sentences if not any(g.fullmatch(s) for g in GRAMMAR)]
print(f"{len(bad)} sentences outside the grammar; the first eight:")
for s in bad[:8]:
    print("  ", ascii(s))
kinds = Counter()
for t in texts:
    names = {w for w in re.findall(r"\w+", t) if w in WORDS["n"]}
    animals = {w for w in re.findall(r"\w+", t) if w in WORDS["p"]}
    if len(names) != 1 or len(animals) != 1:
        kinds[(len(names), len(animals))] += 1
print("inconsistent stories by (children, animals) named:", sorted(kinds.items()))
