import json
import random
from collections import Counter

from lab.dedup import jaccard, near_duplicates, shingles
from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-05"
pages = [json.loads(line) for line in open(OUT / "pages.jsonl", encoding="utf8")]
pages = [p for p in pages if p["text"]]
clusters = near_duplicates([p["text"] for p in pages], threshold=0.8)
print(f"the crawl: {len(clusters)} clusters, sizes {sorted(Counter(len(c) for c in clusters).items())}")

# A chain: each revision of an article changes a few words of the one before.
rng = random.Random(0)
words = max((p["text"] for p in pages if p["kind"] == "content"), key=len).split()[:400]
revisions = [words]
for _ in range(11):
    edited = list(revisions[-1])
    for i in rng.sample(range(len(edited)), 8):
        edited[i] = f"edit{rng.randrange(10**6)}"
    revisions.append(edited)
texts = [" ".join(w) for w in revisions]
print("a chain of 12 revisions: clusters", near_duplicates(texts, threshold=0.8),
      f"Jaccard of neighbours {jaccard(shingles(texts[0]), shingles(texts[1])):.3f},"
      f" of the first and last {jaccard(shingles(texts[0]), shingles(texts[-1])):.3f}")

# Short pages of one site: the site's banner, menus and footer around a heading of a few words.
for p in pages:
    template = [line for line in p["raw"].splitlines() if line not in p["text"]]
    if p["kind"] == "content" and not p["dup_kind"] and len(" ".join(template).split()) >= 100:
        break
headings = [" ".join(rng.sample(words, 5)) for _ in range(100)]
short = ["\n".join(template[:-1] + [h, template[-1]]) for h in headings]
found, alone = near_duplicates(short, threshold=0.8), near_duplicates(headings, threshold=0.8)
print(f"100 short pages, a template of {len(' '.join(template).split())} words and a heading of 5:"
      f" {len(found)} cluster of {len(found[0])} pages; without the template, {len(alone)} clusters")
