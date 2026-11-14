from collections import Counter

from lab.corpus import LANGUAGES, load_language
from lab.rag import Store, chunk
from questions import SENTENCE

store = Store()  # the same 473 paragraphs of physics and biology, in eight languages
paragraphs = {lang: load_language(lang).split("\n\n") for lang in LANGUAGES}
for lang, paras in paragraphs.items():
    for i, text in enumerate(paras):
        store.add(chunk(f"{lang}/{i}", text, 2000, meta={"lang": lang, "para": i}))
print(f"{len(store)} chunks in {len(LANGUAGES)} languages")
for where in (None, {"lang": "en"}):
    copies, crowded = 0, Counter()
    for i, text in enumerate(paragraphs["en"]):
        hits = store.search(SENTENCE.split(text)[0], 5, "lexical", where)
        n = sum(c.meta["para"] == i and c.meta["lang"] != "en" for c in hits)
        copies, crowded[min(n, 2)] = copies + n, crowded[min(n, 2)] + 1
    print(f"filter {where}: translations per top 5 {copies / len(paragraphs['en']):.2f}; "
          f"with 0, 1, 2+: {crowded[0]}, {crowded[1]}, {crowded[2]}")
