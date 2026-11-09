import re
import zlib
from collections import Counter

from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-03"
STREAM = re.compile(rb"/FlateDecode >>\nstream\n(.*?)\nendstream", re.S)
TEXT = re.compile(r"1 0 0 1 (-?[\d.]+) (-?[\d.]+) Tm\s*(\[.*?\]\s*TJ|\((?:[^()\\]|\\.)*\)\s*Tj)", re.S)
STRING = re.compile(r"\((?:[^()\\]|\\.)*\)")


def unescape(s):
    """A PDF string without its parentheses, its backslash escapes undone."""
    return re.sub(r"\\(.)", r"\1", s[1:-1])


def pdf_strings(pdf):
    """(page, x, y, text) for each string drawn by a text matrix (Tm) then Tj or TJ."""
    out = []
    for page, data in enumerate(STREAM.findall(pdf)):
        ops = zlib.decompress(data).decode("latin-1")
        for x, y, shown in TEXT.findall(ops):
            out.append((page, float(x), float(y), "".join(unescape(s) for s in STRING.findall(shown))))
    return out


def recalls(extracted, gold):
    """Word recall and adjacent-pair recall, counted as multisets, and the share of sentences found whole."""
    def pairs(words):
        return Counter(zip(words, words[1:], strict=False))
    e, g = extracted.split(), gold.split()
    flat = " ".join(e)
    sentences = re.split(r"(?<=[.;?!]) ", " ".join(g))
    return (sum((Counter(e) & Counter(g)).values()) / len(g), sum((pairs(e) & pairs(g)).values()) / (len(g) - 1),
            sum(s in flat for s in sentences) / len(sentences))


pdf = (OUT / "two_columns.pdf").read_bytes()
gold = (OUT / "two_columns.txt").read_text(encoding="utf8")
strings = pdf_strings(pdf)
lines = [s[3] for s in sorted(strings, key=lambda s: (s[0], -s[2], s[1]))]  # top to bottom, then left to right
print("top to bottom, left to right:")
for line in lines[1:5]:
    print("  " + line)
words, pairs, whole = recalls(" ".join(lines), gold)
print(f"word recall {words:.3f}, pair recall {pairs:.3f}, sentences whole {whole:.3f}")
