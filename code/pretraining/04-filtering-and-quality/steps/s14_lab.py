import json
import re
import statistics

from lab.corpus import LANGUAGES, load_documents, load_language
from lab.quality import CharNgram, QualityFilter, audit
from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-04"
JUNK = {"spam", "salad", "listing", "lorem", "gibberish", "parked", "linkfarm"}
RULES = QualityFilter({"chars": (200, None), "repeated_lines": (None, 0.3), "digits": (None, 0.1)})
CODE_LINE = re.compile(r"^\s*(def |class |import |from |return |for |if |#)|[=:]\s*$|\)$")
BUDGET = 0.05  # a protected class may lose at most 5 %, upper end of the 95 % interval

pages = [json.loads(line) for line in open(OUT / "pages.jsonl", encoding="utf8")]
reference = {lang: load_language(lang).split("\n\n") for lang in LANGUAGES}
models = {lang: CharNgram(4).train(p[:378]) for lang, p in reference.items()}
models["en"] = CharNgram(4).train(text for _, _, text in load_documents("base", "val"))
limit = {lang: statistics.median(models[lang].bits_per_char(t) for t in p[378:] if t) + 0.8
         for lang, p in reference.items()}


def looks_like_code(text):
    lines = [line for line in text.splitlines() if line.strip()]
    return sum(bool(CODE_LINE.search(line)) for line in lines) >= 0.3 * max(1, len(lines))


def keep(page):
    """Cheap rules first; code is kept and sent to its own stream; then the model of the page's language."""
    ok, why = RULES.keep(page["text"])
    if not ok:
        return ok, why
    if looks_like_code(page["text"]):
        return True, "code"
    return models[page["lang"]].bits_per_char(page["text"]) <= limit[page["lang"]], "perplexity"


def group(page):
    return ("junk" if page["label"] in JUNK else page["label"] if page["label"] in ("prose", "code")
            else "other languages" if page["label"] in LANGUAGES else "other pages")


report = audit(keep, ((p, group(p)) for p in pages))
print(f"{'class':<17}{'pages':>6}{'removed':>9}{'95 % interval':>16}  budget")
for name in ("junk", "other pages", "prose", "code", "other languages"):
    r = report[name]
    verdict = "-" if name in ("junk", "other pages") else "ok" if r["interval"][1] <= BUDGET else "OVER"
    low, high = r["interval"]
    print(f"{name:<17}{r['seen']:6d}{r['removed']:9d}{f'[{low:.3f}, {high:.3f}]':>16}  {verdict}")
print("prose pages sent to the code stream:", sum(looks_like_code(p["text"]) for p in pages if p["label"] == "prose"))
