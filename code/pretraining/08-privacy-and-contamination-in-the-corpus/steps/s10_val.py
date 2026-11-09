from collections import Counter

from lab.crawl import load_truth
from lab.dedup import stable_hash
from lab.privacy import find_pii, scrub

pages = [t for t in load_truth(0, 4000).values() if t.get("gold")]
split = {p["url"]: "val" if stable_hash(p["host"].encode()) % 10 == 0 else "train" for p in pages}  # by site


def prepare(pages):
    """The pipeline as first written: the training split is scrubbed, and the validation split is written as it is."""
    return {url: scrub(p["gold"]) if split[url] == "train" else p["gold"] for url, p in ((p["url"], p) for p in pages)}


out = prepare(pages)
check = Counter(s.kind for url, text in out.items() if split[url] == "train" for s in find_pii(text))
print(f"check of the training split after scrubbing: {sum(check.values())} spans found")
left = Counter(s.kind for url, text in out.items() if split[url] == "val" for s in find_pii(text))
n_val = sum(v == "val" for v in split.values())
print(f"validation split: {n_val} pages, {sum(bool(find_pii(out[u])) for u, v in split.items() if v == 'val')} with"
      f" personal data, {dict(left)}")
