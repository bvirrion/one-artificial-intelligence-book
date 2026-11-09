import itertools
import json
import time
from collections import defaultdict

from lab.dedup import near_duplicates
from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-05"
pages = [json.loads(line) for line in open(OUT / "pages.jsonl", encoding="utf8")]
pages = [p for p in pages if p["text"]]  # empty pages are dropped before deduplication, not clustered
by_url = {p["url"]: p for p in pages}


def root(p):
    """The page a planted copy was made from, followed back to the first original."""
    while p["dup_of"] and p["dup_of"] in by_url:
        p = by_url[p["dup_of"]]
    return p["url"]


family = defaultdict(list)
for i, p in enumerate(pages):
    family[root(p)].append(i)
true_pairs = {pair for f in family.values() for pair in itertools.combinations(f, 2)}
print(f"{len(pages)} non-empty pages; {len(true_pairs)} pairs share a planted original")
print(f"{'threshold':>9}{'clusters':>10}{'pairs found':>13}{'precision':>11}{'recall':>8}{'seconds':>9}")
for threshold in (0.9, 0.8, 0.7, 0.5):
    start = time.perf_counter()
    clusters = near_duplicates([p["text"] for p in pages], threshold=threshold)
    seconds = time.perf_counter() - start
    found = {pair for c in clusters for pair in itertools.combinations(c, 2)}
    right = len(found & true_pairs)
    print(f"{threshold:9.1f}{len(clusters):10d}{len(found):13d}{right / max(1, len(found)):11.3f}"
          f"{right / len(true_pairs):8.3f}{seconds:9.2f}")
