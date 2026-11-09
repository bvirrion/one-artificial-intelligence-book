import re
import zlib
from collections import Counter

from lab.corpus import load_documents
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


def dehyphenate(text, vocabulary):
    """Join a word broken by a hyphen at a line end when the joined word is known; else keep the hyphen."""
    def join(m):
        word = m.group(1) + m.group(2)
        return word if word.lower() in vocabulary else f"{m.group(1)}-{m.group(2)}"
    return re.sub(r"([A-Za-z]+)-\n([A-Za-z]+)", join, text)


pdf = (OUT / "two_columns.pdf").read_bytes()
gold = (OUT / "two_columns.txt").read_text(encoding="utf8")
strings = [s for s in pdf_strings(pdf) if 40 < s[2] < 800]  # no running header, no page number
xs = sorted({s[1] for s in strings})
starts = [x for i, x in enumerate(xs) if i == 0 or x - xs[i - 1] > 100]  # a gap of 100 points opens a column
print(f"columns start at x = {starts}")
column = {x: sum(start <= x for start in starts) for x in xs}
lines = [s[3] for s in sorted(strings, key=lambda s: (s[0], column[s[1]], -s[2]))]
print("the lines that end with a hyphen:", sum(line.endswith("-") for line in lines))
others = " ".join(text for _, _, text in load_documents("base") if text not in gold)  # not the PDF's own text
vocabulary = {w.lower() for w in re.findall(r"[A-Za-z]+", others)}
text = dehyphenate("\n".join(lines), vocabulary)
kept = re.findall(r"[A-Za-z]+-\n[A-Za-z]+", text)
print(f"{len(vocabulary):,} words known; hyphens kept at a line end: {[k.replace(chr(10), '') for k in kept]}")
words, pairs, whole = recalls(text, gold)
print(f"word recall {words:.3f}, pair recall {pairs:.3f}, sentences whole {whole:.3f}")
