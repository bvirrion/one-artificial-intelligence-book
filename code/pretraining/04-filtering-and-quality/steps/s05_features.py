import json
import statistics
from collections import Counter, defaultdict

from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-04"
STOP_WORDS = set("the of and to a in is that it for as with on are be by this was or from at an which its not but they "
                 "has have we can their one more than when so if these all also there".split())


def features(text):
    """Six numbers per document: shares of letters and digits, mean word and line length, stop words, repeats."""
    words = text.split()
    lines = [line for line in text.splitlines() if line.strip()]
    seen = Counter(lines)
    return {"letters": sum(c.isalpha() for c in text) / len(text),
            "digits": sum(c.isdigit() for c in text) / len(text),
            "word_length": sum(len(w) for w in words) / len(words),
            "line_length": sum(len(line) for line in lines) / len(lines),
            "stop_words": sum(w.lower().strip(".,;:!?()") in STOP_WORDS for w in words) / len(words),
            "repeated_lines": sum(n for n in seen.values() if n > 1) / len(lines)}


pages = [json.loads(line) for line in open(OUT / "pages.jsonl", encoding="utf8")]
print(f"{len(pages)} pages")
values = defaultdict(list)
for page in pages:
    for name, value in features(page["text"]).items():
        values[page["label"], name].append(value)
labels = sorted({page["label"] for page in pages}, key=lambda x: -sum(p["label"] == x for p in pages))
for name in ("letters", "digits", "word_length", "line_length", "stop_words", "repeated_lines"):
    print(f"{name:<15}" + "".join(f"{statistics.median(values[label, name]):8.2f}" for label in labels))
