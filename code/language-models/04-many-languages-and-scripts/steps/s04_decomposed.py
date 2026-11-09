import unicodedata

from lab.corpus import load_language
from lab.data import DATA
from lab.tokenizer import Tokenizer

tok = Tokenizer.load(DATA / "merges_512.json")
paragraphs = load_language("fr").split("\n\n")
decomposed = [unicodedata.normalize("NFD", p) for p in paragraphs]
print(f"{sum(a != b for a, b in zip(paragraphs, decomposed, strict=True))} of {len(paragraphs)} paragraphs change")
print(f"exact duplicates found against the clean copy: {len(set(paragraphs) & set(decomposed))}")
restored = [unicodedata.normalize("NFC", p) for p in decomposed]
print(f"after NFC on both: {len(set(paragraphs) & set(restored))}")

word = "\u00e9nergie"
clean, nfd = "\n\n".join(paragraphs), "\n\n".join(decomposed)
print(f"{ascii(word)} found {clean.count(word)} times in the clean copy, {nfd.count(word)} in the other")
print(f"tokens: clean {len(tok.encode(clean))}, decomposed {len(tok.encode(nfd))}")
