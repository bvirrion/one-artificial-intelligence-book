import json
import re
from collections import Counter

from lab.crawl import load_truth
from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-04"
BLOCKLIST = {"kill", "killed", "kills", "attack", "attacks", "drug", "drugs", "death", "deaths", "breast", "sex"}

truth = load_truth(0, 4000)
pages = [json.loads(line) for line in open(OUT / "pages.jsonl", encoding="utf8")]
prose = [p for p in pages if p["label"] == "prose"]
print(f"a page goes if it holds any of {len(BLOCKLIST)} words; {len(prose)} pages of English prose")
print(f"{'subject':<11}{'pages':>6}{'removed':>9}{'share':>8}  words found most often")
for domain in ("math", "physics", "chemistry", "earth", "quant", "biology"):
    group = [p for p in prose if truth[p["url"]]["domain"] == domain]
    reasons, removed = Counter(), 0
    for p in group:
        hits = BLOCKLIST & set(re.findall(r"[a-z]+", p["text"].lower()))
        removed += bool(hits)
        reasons.update(hits)
    top = ", ".join(f"{word} {n}" for word, n in reasons.most_common(2))
    print(f"{domain:<11}{len(group):6d}{removed:9d}{removed / len(group):8.1%}  {top}")
