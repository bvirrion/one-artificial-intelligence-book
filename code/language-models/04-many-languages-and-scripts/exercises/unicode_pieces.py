"""Exercise 6: let the piece regex see letters in every script, and check what happens to the marks."""
import re
import unicodedata
from collections import Counter
from itertools import pairwise

from lab.corpus import load_language
from lab.tokenizer import PIECE, _merge

LETTERS = re.compile(r" ?[^\W\d_]+| ?\d+| ?[^\w\s]+|\s+|_")
MARKS = "".join(chr(i) for i in range(0x0900, 0x0980) if unicodedata.category(chr(i)) in ("Mn", "Mc"))
WHOLE = re.compile(r" ?(?:[^\W\d_]|[" + MARKS + r"])+| ?\d+| ?[^\w\s]+|\s+|_")


def tokens(regex, lang):
    paragraphs = load_language(lang).split("\n\n")
    fit, held = "\n\n".join(paragraphs[:425]), "\n\n".join(paragraphs[425:])
    pieces = {tuple(p.encode("utf8")): n for p, n in Counter(regex.findall(fit)).items()}
    table = {}
    for new in range(256, 512):
        counts = Counter()
        for piece, n in pieces.items():
            for pair in pairwise(piece):
                counts[pair] += n
        best = min(counts, key=lambda p: (-counts[p], p))
        table[best] = new
        pieces = {tuple(_merge(list(piece), best, new)): n for piece, n in pieces.items()}
    total = 0
    for piece, n in Counter(regex.findall(held)).items():
        ids = list(piece.encode("utf8"))
        while len(ids) > 1:
            pair = min(pairwise(ids), key=lambda p: table.get(p, 1 << 60))
            if pair not in table:
                break
            ids = _merge(ids, pair, table[pair])
        total += n * len(ids)
    return total, len(regex.findall(held))


word = load_language("hi").split()[0]
print("a Hindi word as letters:", len(LETTERS.findall(word)), "pieces; with its marks:", len(WHOLE.findall(word)))
print("a French word under the letter class:", ascii(LETTERS.findall(" mati\u00e8re")))
for lang, regexes in (("fr", (PIECE, LETTERS)), ("hi", (PIECE, LETTERS, WHOLE))):
    for name, regex in zip(("ASCII PIECE", "letters", "letters and marks"), regexes, strict=False):
        n, pieces = tokens(regex, lang)
        print(f"{lang} {name:18} {n:6d} tokens, {pieces:6d} pieces")
