import json
import statistics
from collections import Counter, defaultdict

from lab.runcache import cache_dir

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
LABELS = ["prose", "code", "fr", "id", "hi", "ar", "quiz", "tag", "directory", "spam", "salad", "listing", "lorem",
          "gibberish", "parked", "linkfarm", "navonly"]
NAMES = ["letters", "digits", "word_length", "line_length", "stop_words", "repeated_lines"]
values, empty = defaultdict(list), Counter()
for page in pages:
    empty[page["label"]] += not page["text"].strip()
    for name, value in features(page["text"]).items():
        values[page["label"], name].append(value)
print(f"{'median':<11}{'pages':>6}{'empty':>6}" + "".join(f"{name[:9]:>10}" for name in NAMES))
for label in LABELS:
    n = len(values[label, "letters"])
    print(f"{label:<11}{n:6d}{empty[label]:6d}" + "".join(f"{statistics.median(values[label, name]):10.2f}"
                                                           for name in NAMES))
