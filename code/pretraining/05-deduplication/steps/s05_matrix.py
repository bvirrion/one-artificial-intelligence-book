import json
import resource

import numpy as np
from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-05"
pages = [json.loads(line) for line in open(OUT / "pages.jsonl", encoding="utf8")]
by_url = {p["url"]: p for p in pages}


def shingles(text, k=5):
    """The set of the text's word k-grams, lower-cased."""
    w = text.lower().split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


sets = [shingles(p["text"]) for p in pages if p["text"]]
column = {s: i for i, s in enumerate(sorted(set().union(*sets)))}
print(f"{len(sets)} pages, {len(column):,} distinct shingles")
# A worker of the pipeline gets 4 GB. One matrix product would give every intersection at once.
resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
size = len(sets) * len(column) * 4
print(f"a page-by-shingle matrix of float32 needs {size / 2**30:.1f} GiB")
x = np.zeros((len(sets), len(column)), dtype=np.float32)
for i, s in enumerate(sets):
    x[i, [column[g] for g in s]] = 1
intersections = x @ x.T
