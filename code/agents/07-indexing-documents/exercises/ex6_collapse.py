"""Exercise 6: the store of s11, in eight languages, with the top five collapsed to one chunk
per paragraph instead of filtered to English."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.corpus import LANGUAGES, load_language  # noqa: E402
from lab.rag import Store, chunk  # noqa: E402
from questions import SENTENCE  # noqa: E402

store = Store()
paragraphs = {lang: load_language(lang).split("\n\n") for lang in LANGUAGES}
for lang, paras in paragraphs.items():
    for i, text in enumerate(paras):
        store.add(chunk(f"{lang}/{i}", text, 2000, meta={"lang": lang, "para": i}))


def collapsed(query, k):
    seen, out = set(), []
    for c in store.search(query, 100, "lexical"):
        if c.meta["para"] not in seen:
            seen.add(c.meta["para"])
            out.append(c)
    return out[:k]


english = paragraphs["en"]
for name, search in (("unfiltered", lambda q: store.search(q, 5, "lexical")),
                     ("English only", lambda q: store.search(q, 5, "lexical",
                                                             {"lang": "en"})),
                     ("one per paragraph", lambda q: collapsed(q, 5))):
    found = [search(SENTENCE.split(text)[0]) for text in english]
    in_en = sum(any(c.id == f"en/{i}#0" for c in f) for i, f in enumerate(found))
    in_any = sum(any(c.meta["para"] == i for c in f) for i, f in enumerate(found))
    distinct = sum(len({c.meta["para"] for c in f}) for f in found) / len(found)
    print(f"{name:18} asked: in English {in_en / len(english):.3f}, any language "
          f"{in_any / len(english):.3f}; distinct per top 5 {distinct:.2f}")
