"""Exercise 3: for each sub-family, which of Books 7, 8 and 10 gains most from the synonym
table, in points of the sub-family's sentences?"""
from common import step

s = step("s03_synonyms.py")
for sub in s["SUBS"]:
    n = s["lines"][sub, "sentences"]
    gain = {k: (s["books"].get((sub, "with synonyms", k), 0) - s["books"].get((sub, "keyword table", k), 0)) / n
            for k in ("7", "8", "10")}
    best = max(gain, key=gain.get)
    print(f"{sub:36} " + ", ".join(f"B{k} +{v:.0%}" for k, v in gain.items()) + f"; most: Book {best}")
