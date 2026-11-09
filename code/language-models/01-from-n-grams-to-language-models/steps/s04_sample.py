import random
from collections import Counter
from itertools import pairwise

from lab.data import DATA

text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
alphabet = sorted(set(text))
print(f"{len(text)} characters, {len(alphabet)} different ones")
print(repr(text[:110]))

pairs = Counter(pairwise(text))
print(f"{len(pairs)} different pairs, out of {len(alphabet) ** 2} possible")
for (a, b), n in pairs.most_common(10):
    print(f"{a + b!r:6} {n:6d}")

context = "q"
after = {b: n for (a, b), n in pairs.items() if a == context}
total = sum(after.values())
print(f"after {context!r}, {total} times:")
for b, n in sorted(after.items(), key=lambda kv: -kv[1])[:5]:
    print(f"  {b!r}  {n:5d}  {n / total:.3f}")

table: dict[str, Counter] = {}
for (a, b), n in pairs.items():
    table.setdefault(a, Counter())[b] = n

rng = random.Random(1)
out = "T"
for _ in range(100):
    following = table[out[-1]]
    out += rng.choices(list(following), weights=following.values())[0]
print(repr(out))
