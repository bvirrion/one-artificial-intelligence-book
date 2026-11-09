import re
import zlib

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


pdf = (OUT / "two_columns.pdf").read_bytes()
ops = zlib.decompress(STREAM.findall(pdf)[0]).decode("latin-1").splitlines()
print("the first page's drawing, decompressed:")
for line in ops[:3]:
    print("  " + line)
strings = pdf_strings(pdf)
print(f"{len(strings)} positioned strings; the first five of page 1 and the last two:")
for s in strings[:5] + strings[-2:]:
    print(f"  page {s[0] + 1}  x {s[1]:5.0f}  y {s[2]:5.0f}  {s[3]}")
