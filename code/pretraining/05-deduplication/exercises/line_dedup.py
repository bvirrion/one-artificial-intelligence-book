"""Exercise 6: removing every line that occurs on several pages: what it takes from each kind of page."""
import json
from collections import Counter

from lab.runcache import cache_dir

pages = [json.loads(line) for line in open(cache_dir() / "pretraining-05" / "pages.jsonl", encoding="utf8")]
pages = [p for p in pages if p["text"]]
seen = Counter(line for p in pages for line in set(p["text"].splitlines()))


def kind(p):
    if p["kind"] != "content":
        return "junk and other pages"
    return "code" if p["domain"] == "code" else "planted copies" if p["dup_kind"] else "prose"


print(f"{'pages':<22}{'n':>6}" + "".join(f"{f'on >= {k} pages':>16}" for k in (2, 3, 10)))
for name in ("prose", "planted copies", "code", "junk and other pages"):
    group = [p for p in pages if kind(p) == name]
    total = sum(len(p["text"]) for p in group)
    shares = [sum(len(x) for p in group for x in p["text"].splitlines() if seen[x] >= k) / total for k in (2, 3, 10)]
    print(f"{name:<22}{len(group):6d}" + "".join(f"{s:16.1%}" for s in shares))
print("the longest lines on 10 pages or more:", sorted({x for x, n in seen.items() if n >= 10}, key=len)[-1:])
