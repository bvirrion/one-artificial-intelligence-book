import hashlib
import json
import statistics

from lab.dedup import near_duplicates
from lab.quality import CharNgram
from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-05"
pages = [json.loads(line) for line in open(OUT / "pages.jsonl", encoding="utf8")]
pages = [p for p in pages if p["text"] and p["kind"] == "content"]


def in_val(key):
    """One page in ten goes to validation, by a stable hash of the key."""
    return hashlib.sha256(key.encode("utf8")).digest()[0] < 26


clusters = near_duplicates([p["text"] for p in pages], threshold=0.8)
group = {i: min(pages[j]["url"] for j in c) for c in clusters for i in c}
for name, key in (("split by page, deduplicated after", lambda i: pages[i]["url"]),
                  ("split by cluster, deduplicated before", lambda i: group.get(i, pages[i]["url"]))):
    val = {i for i in range(len(pages)) if in_val(key(i))}
    train = [i for i in range(len(pages)) if i not in val]
    removed = {j for c in clusters for j in [k for k in c if k in train][1:]}
    kept = set(train) - removed  # deduplicate the training side: one page per cluster
    leaked = {i for i in val if any(j in kept for j in next((c for c in clusters if i in c), []))}
    model = CharNgram(6).train(pages[i]["text"] for i in kept)
    bits = {i: model.bits_per_char(pages[i]["text"]) for i in val}
    clean = [bits[i] for i in val - leaked]
    print(f"{name}: {len(val)} validation pages, {len(leaked)} with a copy in training")
    everything, without = statistics.mean(bits.values()), statistics.mean(clean)
    line = f"    bits per character: all {everything:.3f}, without a copy {without:.3f}"
    print(line + (f", with a copy {statistics.mean(bits[i] for i in leaked):.3f}" if leaked else ""))
