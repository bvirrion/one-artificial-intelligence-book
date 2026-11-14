"""The same question with word boundaries: which words held the short forms, what the counts
become, and what each technical family's qualifications name most often."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FAMILIES = ["research scientist", "research engineer", "infrastructure and systems",
            "software engineering", "applied AI and data science", "human data",
            "business and operations", "other"]
TECH = FAMILIES[:5]
SKILL = {"rl": "reinforcement learning", "ml": "machine learning"}


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def total(rows, **match):
    return sum(int(r["postings"]) for r in rows if all(r[k] == v for k, v in match.items()))


for tok in SKILL:
    words = [r for r in load("jobs_token_words.csv") if r["token"] == tok]
    print(f"words holding '{tok}':",
          ", ".join(f"{r['word']} {r['postings']}" for r in words[:5]))
sub, kw = load("jobs_substring.csv"), load("jobs_keywords.csv")
fam = load("jobs_families.csv")
print(f"\n{'family':28}{'postings':>9}" + "".join(
    f"{h:>8}{'word':>6}{h[:2].upper():>6}" for h in ("rl sub", "ml sub")))
for x in FAMILIES:
    cells = [total(fam, family=x)]
    for tok, skill in SKILL.items():
        cells += [total(sub, family=x, token=tok, rule="substring"),
                  total(sub, family=x, token=tok, rule="word"),
                  total(kw, family=x, keyword=skill, where="any")]
    print(f"{x:28}{cells[0]:9}" + "".join(f"{c:>8}" if i % 3 == 0 else f"{c:>6}"
                                          for i, c in enumerate(cells[1:])))
print("\nmost named in qualifications, share of the family's postings:")
for x in TECH:
    n = total(fam, family=x)
    top = Counter({r["keyword"]: 0 for r in kw})
    for r in kw:
        if r["family"] == x and r["where"] == "qualifications":
            top[r["keyword"]] += int(r["postings"])
    print(f"  {x}:", ", ".join(f"{k} {v / n:.0%}" for k, v in top.most_common(3)))
