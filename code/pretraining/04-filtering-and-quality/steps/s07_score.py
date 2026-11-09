import hashlib
import json
import math
from collections import Counter

import numpy as np
from lab.runcache import cache_dir
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = cache_dir() / "pretraining-04"
STOP_WORDS = set("the of and to a in is that it for as with on are be by this was or from at an which its not but they "
                 "has have we can their one more than when so if these all also there".split())


def features(text):
    """Six numbers per document; an empty document gives zeros."""
    words = text.split()
    lines = [line for line in text.splitlines() if line.strip()]
    seen = Counter(lines)
    return {"letters": sum(c.isalpha() for c in text) / max(1, len(text)),
            "digits": sum(c.isdigit() for c in text) / max(1, len(text)),
            "word_length": sum(len(w) for w in words) / max(1, len(words)),
            "line_length": sum(len(line) for line in lines) / max(1, len(lines)),
            "stop_words": sum(w.lower().strip(".,;:!?()") in STOP_WORDS for w in words) / max(1, len(words)),
            "repeated_lines": sum(n for n in seen.values() if n > 1) / max(1, len(lines))}


pages = [json.loads(line) for line in open(OUT / "pages.jsonl", encoding="utf8")]
JUNK = {"spam", "salad", "listing", "lorem", "gibberish", "parked", "linkfarm"}
WANTED = {"prose", "code", "fr", "nl", "es", "pt", "id", "hi", "ar"}
NAMES = ["letters", "digits", "word_length", "line_length", "stop_words", "repeated_lines"]
pages = [p for p in pages if p["label"] in JUNK | WANTED]
x = np.array([[features(p["text"])[name] for name in NAMES] + [math.log1p(len(p["text"]))] for p in pages])
y = np.array([p["label"] in JUNK for p in pages])
test = np.array([hashlib.sha256(p["url"].encode()).digest()[0] < 77 for p in pages])  # 30 % of pages
score = make_pipeline(StandardScaler(), LogisticRegression()).fit(x[~test], y[~test])
junk = score.predict_proba(x[test])[:, 1] > 0.5
print(f"{(~test).sum()} pages to fit, {test.sum()} held out")
print(f"on held-out pages: precision on junk {(junk & y[test]).sum() / junk.sum():.3f},", end=" ")
print(f"recall {(junk & y[test]).sum() / y[test].sum():.3f}")
removed, seen = Counter(), Counter()
for p, flagged in zip((p for p, t in zip(pages, test, strict=True) if t), junk, strict=True):
    seen[p["label"]] += 1
    removed[p["label"]] += flagged
print("  removed: " + ", ".join(f"{label} {removed[label]}/{seen[label]}" for label in sorted(seen, key=seen.get,
                                                                                          reverse=True)))
