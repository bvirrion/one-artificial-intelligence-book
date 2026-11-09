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
