import json
import random
import statistics
import time

from lab.corpus import LANGUAGES, load_documents, load_language
from lab.quality import CharNgram, QualityFilter, audit, wilson
from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-04"
JUNK = {"spam", "salad", "listing", "lorem", "gibberish", "parked", "linkfarm"}
RULES = QualityFilter({"chars": (200, None), "repeated_lines": (None, 0.3), "digits": (None, 0.1)})

pages = [json.loads(line) for line in open(OUT / "pages.jsonl", encoding="utf8")]
curated = CharNgram(4).train(text for _, _, text in load_documents("base", "val"))
reference = {lang: load_language(lang).split("\n\n") for lang in LANGUAGES}
models = {lang: CharNgram(4).train(p[:378]) for lang, p in reference.items()}
models["en"] = curated
typical = {lang: statistics.median(models[lang].bits_per_char(t) for t in p[378:] if t)
           for lang, p in reference.items()}


def english_only(page):
    return curated.bits_per_char(page["text"]) <= 3.6, "perplexity"


def per_language(page):
    return models[page["lang"]].bits_per_char(page["text"]) <= typical[page["lang"]] + 0.8, "perplexity"


def group(page):
    return "junk" if page["label"] in JUNK else "prose" if page["label"] == "prose" else "code" if (
        page["label"] == "code") else "other languages" if page["label"] in LANGUAGES else "other pages"


def share(k, n):
    """k of n, with its 95 % Wilson interval."""
    low, high = wilson(k, n)
    return f"{k}/{n} [{low:.2f}, {high:.2f}]"


print(f"{'stage':<20}{'pages left':>11}{'characters':>12}{'seconds':>9}")
left = pages
for name, keep in (("start", None), ("rules", lambda p: RULES.keep(p["text"])), ("model per language", per_language)):
    start = time.perf_counter()
    left = [p for p in left if keep is None or keep(p)[0]]
    print(f"{name:<20}{len(left):11d}{sum(len(p['text']) for p in left):12,d}{time.perf_counter() - start:9.2f}")
rng = random.Random(0)
print(f"{'filter':<19}{'removed':>8}{'wanted, sample of 40':>24}{'other languages':>24}{'code':>24}")
for name, keep in (("rules", lambda p: RULES.keep(p["text"])), ("English model", english_only),
                   ("model per language", per_language)):
    report = audit(keep, ((p, group(p)) for p in pages))
    removed = [p for p in pages if not keep(p)[0]]
    wanted = sum(group(p) in ("prose", "code", "other languages") for p in rng.sample(removed, 40))  # read by hand
    other, code = report["other languages"], report["code"]
    print(f"{name:<19}{len(removed):8d}{share(wanted, 40):>24}{share(other['removed'], other['seen']):>24}"
          f"{share(code['removed'], code['seen']):>24}")
