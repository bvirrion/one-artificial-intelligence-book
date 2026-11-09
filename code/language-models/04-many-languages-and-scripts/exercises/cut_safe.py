"""Exercise 4: cut bytes on a character boundary, then see that a code point is not yet a letter."""
import unicodedata

from lab.corpus import LANGUAGES, load_language


def cut(text, limit):
    raw = text.encode("utf8")[: limit + 1]
    end = min(limit, len(raw))
    while end and end < len(raw) and raw[end] & 0xC0 == 0x80:
        end -= 1
    return raw[:end].decode("utf8")


for lang in LANGUAGES:
    head = cut(load_language(lang), 100)
    left = len(head.encode("utf8"))
    print(f"{lang}: {left} bytes kept, ends {ascii(head[-3:])}")
marks = 0
total = 0
text = load_language("hi")
for limit in range(100, 20100, 100):
    head = cut(text, limit)
    total += 1
    marks += unicodedata.category(text[len(head)]) in ("Mn", "Mc")
print(f"Hindi: of {total} cuts on a character boundary, {marks} separate a letter from its mark")
