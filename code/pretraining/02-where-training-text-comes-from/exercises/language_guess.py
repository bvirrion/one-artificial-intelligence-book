"""Exercise 5: guess each page's language from its text, and compare the guess and the header with the plant."""
import re
from collections import Counter

from _step import run

ns = run("s07_sources.py", stop="truth = load_truth(0, 4000)")
paragraphs = ns["paragraphs"]
truth, records = ns["load_truth"](0, 4000), ns["iter_warc"](ns["make_mini_crawl"]())
WORDS = {"en": "the and of is to in that it", "fr": "le la les et des est une du",
         "nl": "de het een en van is niet zijn", "es": "el la los las y que es una",
         "pt": "o os as e que um uma do", "id": "yang dan di ini itu dengan untuk dari"}
WORDS = {lang: set(words.split()) for lang, words in WORDS.items()}


def guess(text):
    letters = [c for c in text if c.isalpha()]
    for lang, low, high in (("hi", 0x0900, 0x097F), ("ar", 0x0600, 0x06FF)):
        if sum(low <= ord(c) <= high for c in letters) > 0.3 * len(letters):
            return lang
    return max(WORDS, key=scores(text).get)


def scores(text):
    words = Counter(re.findall(r"[a-z]+", text.lower()))
    return {lang: sum(words[w] for w in WORDS[lang]) for lang in WORDS}


def margin(text):
    """The best language's count of common words over the runner-up's: 1 is a tie."""
    best, second = sorted(scores(text).values())[-2:][::-1]
    return best / max(second, 1)


table, closest = Counter(), {}
for r in records:
    t = truth.get(r.url, {})
    if t.get("kind") != "content" or t.get("domain") == "code" or r.status != 200:
        continue
    lang = t["lang"]
    table[lang, "pages"] += 1
    text = "\n".join(paragraphs(r.body))
    table[lang, "guess wrong"] += guess(text) != lang
    if lang not in ("hi", "ar"):
        closest[lang] = min(closest.get(lang, 99.0), margin(text))
    table[lang, "header wrong"] += r.http.get("Content-Language") != lang
print(f"{'planted':<9}{'pages':>6}{'guess wrong':>13}{'header wrong or missing':>25}{'closest call':>14}")
for lang in ("en", "fr", "nl", "es", "pt", "id", "hi", "ar"):
    call = f"{closest[lang]:14.2f}" if lang in closest else f"{'-':>14}"
    print(f"{lang:<9}{table[lang, 'pages']:6d}{table[lang, 'guess wrong']:13d}{table[lang, 'header wrong']:25d}{call}")
