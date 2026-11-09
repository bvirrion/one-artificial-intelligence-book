import random
import re
from collections import Counter

from lab.corpus import load_documents
from lab.crawl import quiz_item
from lab.privacy import overlap_report

books = [p for _, _, text in load_documents("base", "train") for p in text.split("\n\n") if p]
rng, test = random.Random(2026), []
while len(test) < 300:  # the benchmark of the canary search: 300 distinct items
    q, a = quiz_item(rng)
    test += [(q, a)] if (q, a) not in test else []


def reword(q):
    """The same question in other words, as a web page that copied it might have it."""
    if m := re.fullmatch(r"What is (\d+) \+ (\d+)\?", q):
        return f"Add {m[1]} and {m[2]}."
    if m := re.fullmatch(r"How many grams are there in (\S+) kilograms\?", q):
        return f"Convert {m[1]} kg to grams."
    m = re.fullmatch(r"A rectangle is (\d+) cm by (\d+) cm\. What is its area in square centimetres\?", q)
    return f"Find the area of a {m[1]} cm by {m[2]} cm rectangle."


order = random.Random(1).sample(range(300), 50)  # fifty items leak, in five groups of ten
GROUPS = [("word for word", 1), ("word for word", 10), ("word for word", 100), ("word for word", 1000),
          ("reworded", 1000)]
leaked = {}
for g, (how, copies) in enumerate(GROUPS):
    for i in order[10 * g:10 * g + 10]:
        q, a = test[i]
        leaked[i] = (g, [f"Q: {q if how == 'word for word' else reword(q)} A: {a}"] * copies)
train = books + [line for _, lines in leaked.values() for line in lines]
report = overlap_report(train, [f"Q: {q} A: {a}" for q, a in test])
print(f"training text: {len(books):,} paragraphs of the books and {len(train) - len(books):,} leaked lines")
print(f"{'leak':>14}{'copies':>8}{'flagged exact':>15}{'flagged near':>14}")
for g, (how, copies) in enumerate(GROUPS):
    mine = [i for i, (gg, _) in leaked.items() if gg == g]
    print(f"{how:>14}{copies:8,d}{sum(i in report['exact_items'] for i in mine):12d}/10"
          f"{sum(i in report['near_items'] for i in mine):11d}/10")
clean = [i for i in range(300) if i not in leaked]
for kind in ("exact", "near"):
    wrong = Counter(" ".join(test[i][0].split()[:2]) for i in clean if i in report[f"{kind}_items"])
    print(f"never leaked, flagged {kind}: {sum(wrong.values())} of {len(clean)}, by first words: {dict(wrong)}")
print("a reworded item:", leaked[order[40]][1][0], " the test item:", "Q: {} A: {}".format(*test[order[40]]))
