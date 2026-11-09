import hashlib
import json
from collections import Counter, defaultdict

from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-05"
pages = [json.loads(line) for line in open(OUT / "pages.jsonl", encoding="utf8")]
by_url = {p["url"]: p for p in pages}


def twins(key):
    """The URLs of pages that share their key with at least one other page."""
    groups = defaultdict(list)
    for p in pages:
        groups[hashlib.sha256(key(p).encode("utf8")).hexdigest()].append(p["url"])
    return {u for g in groups.values() if len(g) > 1 for u in g}


def normal(text):
    """Lower case, white space collapsed: two spellings of the same text become one."""
    return " ".join(text.lower().split())


copy = next(p for p in pages if p["dup_kind"] == "exact" and p["text"] != by_url[p["dup_of"]]["text"])
original = by_url[copy["dup_of"]]["text"].splitlines()
print("an exact copy's extra lines:", [ascii(x) for x in copy["text"].splitlines() if x not in original])
seen = Counter(line for p in pages for line in set(p["text"].splitlines()))
print("lines on the most pages:", [(ascii(x[:30]), n) for x, n in seen.most_common(4)])


def without_repeats(text, at_least=3):
    """The text without the lines that occur on `at_least` pages or more."""
    return "\n".join(line for line in text.splitlines() if seen[line] < at_least)


print(f"{'key':<34}" + "".join(f"{kind:>11}" for kind in ("exact", "normalised", "near", "chain")) + "  others")
for name, key in (("extracted text", lambda p: p["text"]), ("normalised", lambda p: normal(p["text"])),
                  ("normalised, repeated lines out", lambda p: normal(without_repeats(p["text"])))):
    found = twins(key)
    counts = [sum(p["url"] in found for p in pages if p["dup_kind"] == kind)
              for kind in ("exact", "normalised", "near", "chain")]
    others = sum(p["url"] in found for p in pages) - sum(counts)
    print(f"{name:<34}" + "".join(f"{n:11d}" for n in counts) + f"{others:8d}")
code = [p for p in pages if p["domain"] == "code"]
hit = [p for p in code if without_repeats(p["text"]) != p["text"]]
print(f"code pages that lose a line to the repeat rule: {len(hit)} of {len(code)}, e.g.",
      [ascii(x) for x in hit[0]["text"].splitlines() if seen[x] >= 3][:3])
