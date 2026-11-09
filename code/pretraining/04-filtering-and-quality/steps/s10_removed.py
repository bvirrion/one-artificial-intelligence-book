import json
import statistics

from lab.corpus import LANGUAGES, load_documents, load_language
from lab.quality import CharNgram
from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-04"
THRESHOLD = 3.6  # the best F1 of the sweep, tuned on English prose against junk

pages = [json.loads(line) for line in open(OUT / "pages.jsonl", encoding="utf8")]
score = json.loads((OUT / "perplexity.json").read_text())
with_maths = {p["url"] for p in pages if p["label"] == "prose" and p["text"].count("$") >= 10}
print(f"{'class':<16}{'pages':>6}{'removed at 3.6':>16}")
for name in ("prose", "maths in prose", "code", *LANGUAGES[1:]):
    group = [p for p in pages if (p["url"] in with_maths if name == "maths in prose" else p["label"] == name)]
    removed = sum(score[p["url"]] is None or score[p["url"]] > THRESHOLD for p in group)
    print(f"{name:<16}{len(group):6d}{removed / len(group):16.1%}")

# The repair: one reference model per language, and the same distance above that language's typical text.
reference = {lang: load_language(lang).split("\n\n") for lang in LANGUAGES}
models = {lang: CharNgram(4).train(paragraphs[:378]) for lang, paragraphs in reference.items()}
curated = CharNgram(4).train(text for _, _, text in load_documents("base", "val"))
typical = {lang: statistics.median(models[lang].bits_per_char(t) for t in reference[lang][378:] if t)
           for lang in LANGUAGES}
margin = THRESHOLD - statistics.median(curated.bits_per_char(t) for t in reference["en"][378:] if t)
print(f"the threshold is {margin:.2f} bits above typical English; typical text of each language, own model:")
print("  " + ", ".join(f"{lang} {bits:.2f}" for lang, bits in typical.items()))
print(f"{'held out':<10}{'paragraphs':>11}{'English model':>15}{'own model':>11}")  # never trained on
for lang in LANGUAGES:
    held = [t for t in reference[lang][378:] if t]
    english = sum(curated.bits_per_char(t) > THRESHOLD for t in held)
    own = sum(models[lang].bits_per_char(t) > typical[lang] + margin for t in held)
    print(f"{lang:<10}{len(held):11d}{english / len(held):15.1%}{own / len(held):11.1%}")
