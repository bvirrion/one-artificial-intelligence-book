"""The same mapping with a synonym table typed from the outline's chapter titles
(data/industry/systems_synonyms.csv): each systems word a posting uses, sent to the chapter
that teaches it. Which synonyms reach sentences the keyword table missed."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SUBS = ["kernels, compilers and performance", "inference and serving",
        "infrastructure and platforms"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


lines = {(r["subfamily"], r["measure"]): int(r["sentences"])
         for r in load("jobs_systems_lines.csv")}
books = {(r["subfamily"], r["rule"], r["book"]): int(r["sentences"])
         for r in load("jobs_systems_books.csv")}
print(f"{'keyword table > with synonyms':36}" + "".join(f"{h:>11}" for h in
                                                       ("covered", "B7", "B8", "B10")))
for s in SUBS + ["data centres and hardware", "networking", "security"]:
    n = lines[s, "sentences"]
    pairs = [(lines[s, "keyword table"], lines[s, "with synonyms"])]
    pairs += [(books.get((s, "keyword table", k), 0), books.get((s, "with synonyms", k), 0))
              for k in ("7", "8", "10")]
    print(f"{s:36}" + "".join(f"{a / n:5.0%} >{b / n:4.0%}" for a, b in pairs))
rescue = Counter()
for r in load("jobs_systems_rescue.csv"):
    if r["subfamily"] in SUBS:
        rescue[r["synonym"]] += int(r["sentences"])
book = {r["term"]: r["book"] for r in load("systems_synonyms.csv")}
print("\nsynonyms that reach most missed sentences in the first three sub-families:")
for t, k in rescue.most_common(8):
    print(f"  {t:24} Book {book[t]:3} {k:4}")
