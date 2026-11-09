import unicodedata

from lab.corpus import LANGUAGES, load_language


def clusters(text):
    """Characters as a reader counts them, roughly: a mark or a format character joins the one before it."""
    return sum(unicodedata.category(c) not in ("Mn", "Mc", "Cf") for c in text)


print("lang  bytes  code points  clusters  bytes/point")
for lang in LANGUAGES:
    first = load_language(lang).split("\n\n")[0]
    size = len(first.encode("utf8"))
    print(f"{lang:4} {size:6d} {len(first):12d} {clusters(first):9d} {size / len(first):12.2f}")
