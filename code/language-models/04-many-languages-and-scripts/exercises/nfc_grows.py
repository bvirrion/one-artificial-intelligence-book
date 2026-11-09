"""Exercise 5: does NFC always make text shorter, and does our Hindi hold the characters where it would not?"""
import unicodedata

from lab.corpus import load_language

for c in ("\u00e9", "e\u0301", "\u0958", "\u0915\u093c", "\u2126"):
    out = unicodedata.normalize("NFC", c)
    print(f"{ascii(c):16} -> {ascii(out):16} {len(c)} -> {len(out)} code points")
text = load_language("hi")
print("U+0958 to U+095F in the Hindi text:", sum("\u0958" <= c <= "\u095f" for c in text))
print("nukta U+093C in the Hindi text:", text.count("\u093c"))
