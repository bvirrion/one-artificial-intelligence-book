"""Exercise 5: which page of a cluster to keep, and how often each rule keeps the original rather than a copy."""
import json

from lab.dedup import near_duplicates
from lab.runcache import cache_dir

pages = [json.loads(line) for line in open(cache_dir() / "pretraining-05" / "pages.jsonl", encoding="utf8")]
pages = [p for p in pages if p["text"]]
clusters = near_duplicates([p["text"] for p in pages], threshold=0.8)
with_original = [c for c in clusters if any(not pages[i]["dup_kind"] for i in c)]
print(f"{len(clusters)} clusters, {len(with_original)} of them hold an original page")
RULES = {
    "first in crawl order": lambda c: c[0],
    "smallest URL": lambda c: min(c, key=lambda i: pages[i]["url"]),
    "shortest URL": lambda c: min(c, key=lambda i: (len(pages[i]["url"]), pages[i]["url"])),
    "longest text": lambda c: max(c, key=lambda i: (len(pages[i]["text"]), pages[i]["url"])),
    "shortest text": lambda c: min(c, key=lambda i: (len(pages[i]["text"]), pages[i]["url"])),
}
for name, rule in RULES.items():
    right = sum(not pages[rule(c)]["dup_kind"] for c in with_original)
    print(f"{name:<22} keeps the original in {right} of {len(with_original)}")
