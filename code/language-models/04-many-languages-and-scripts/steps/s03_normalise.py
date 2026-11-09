import unicodedata

from lab.corpus import LANGUAGES, load_language, load_text

one = "\u00e9"
two = "e\u0301"
print(ascii(one), ascii(two), "equal:", one == two)
print("bytes:", list(one.encode("utf8")), list(two.encode("utf8")))
print("in a set:", len({one, two}), "different strings")

for form in ("NFC", "NFD", "NFKC"):
    print(form, [ascii(unicodedata.normalize(form, s)) for s in (one, two, "x\u00b2", "\ufb01re", "\u2460")])

for name, text in [("base", load_text("base"))] + [(lang, load_language(lang)) for lang in LANGUAGES]:
    same = [unicodedata.normalize(form, text) == text for form in ("NFC", "NFKC")]
    print(f"{name:5} {len(text):8d} characters, unchanged by NFC {same[0]}, by NFKC {same[1]}")
