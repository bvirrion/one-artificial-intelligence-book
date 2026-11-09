import difflib
import json
import random
import statistics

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


near = next(p for p in pages if p["dup_kind"] == "near")
a, b = near["text"].split(), by_url[near["dup_of"]]["text"].split()
same = sum(m.size for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
print(f"a near copy: {len(a)} words, {len(a) - same} of them not in the original; Jaccard of 5-word shingles"
      f" {jaccard(shingles(near['text']), shingles(by_url[near['dup_of']]['text'])):.3f}")
print(f"{'pairs':<30}{'n':>5}{'min':>7}{'median':>8}{'max':>7}")
rng = random.Random(0)
articles = [p for p in pages if p["kind"] == "content" and not p["dup_kind"] and p["text"]]
groups = {kind: [(p, by_url[p["dup_of"]]) for p in pages if p["dup_kind"] == kind and p["dup_of"] in by_url]
          for kind in ("exact", "normalised", "near", "chain")}
groups["same subject, unrelated"] = [tuple(rng.sample([p for p in articles if p["domain"] == d], 2))
                                     for d in ("math", "physics", "biology") for _ in range(100)]
for name, pairs in groups.items():
    j = [jaccard(shingles(x["text"]), shingles(y["text"])) for x, y in pairs]
    print(f"{name:<30}{len(j):5d}{min(j):7.3f}{statistics.median(j):8.3f}{max(j):7.3f}")
