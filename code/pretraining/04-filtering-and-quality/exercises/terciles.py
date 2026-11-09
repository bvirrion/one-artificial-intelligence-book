"""Exercise 8: CCNet's head, middle and tail, per language, on the crawl's pages."""
import contextlib
import io
from collections import Counter

from _step import run

with contextlib.redirect_stdout(io.StringIO()):
    ns = run("s14_lab.py")
pages, models = ns["pages"], ns["models"]
JUNK = {"spam", "salad", "listing", "lorem", "gibberish", "parked", "linkfarm"}
bucket = Counter()
for lang in ("en", "fr", "hi"):
    group = [p for p in pages if p["lang"] == lang and p["text"]]
    scored = sorted(group, key=lambda p: models[lang].bits_per_char(p["text"]))
    third = len(scored) / 3
    for i, p in enumerate(scored):
        part = "head" if i < third else "middle" if i < 2 * third else "tail"
        kind = "junk" if p["label"] in JUNK else "wanted" if p["label"] in ("prose", "code", lang) else "other"
        bucket[lang, part, kind] += 1
    print(f"{lang}: {len(group)} pages identified as {lang}")
    for part in ("head", "middle", "tail"):
        counts = "  ".join(f"{kind} {bucket[lang, part, kind]:4d}" for kind in ("wanted", "junk", "other"))
        print(f"  {part:<7}{counts}")
