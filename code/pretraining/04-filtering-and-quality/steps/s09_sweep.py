import json

from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-04"
JUNK = {"spam", "salad", "listing", "lorem", "gibberish", "parked", "linkfarm"}

pages = [json.loads(line) for line in open(OUT / "pages.jsonl", encoding="utf8")]
score = json.loads((OUT / "perplexity.json").read_text())
english = [p for p in pages if p["label"] in JUNK | {"prose"}]  # tuned on English prose against junk, as is usual
print(f"{len(english)} pages: {sum(p['label'] == 'prose' for p in english)} of prose, the rest junk")
print(f"{'drop above':>10}{'junk removed':>14}{'precision':>11}{'prose removed':>15}")
best = None
for threshold in (3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.5, 5.0, 5.5, 6.0):
    removed = [p for p in english if score[p["url"]] is None or score[p["url"]] > threshold]
    junk = sum(p["label"] in JUNK for p in removed)
    recall, precision = junk / sum(p["label"] in JUNK for p in english), junk / max(1, len(removed))
    prose = sum(p["label"] == "prose" for p in removed)
    print(f"{threshold:10.1f}{recall:14.3f}{precision:11.3f}{prose:15d}")
    f1 = 2 * precision * recall / (precision + recall)
    best = max(best or (f1, threshold), (f1, threshold))
print(f"best F1 {best[0]:.3f} at {best[1]} bits per character")
