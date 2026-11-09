import time

from lab.data import DATA
from lab.tokenizer import PIECE, Tokenizer

tok = Tokenizer.load(DATA / "merges_512.json")
text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
words = PIECE.findall(text)
print(f"{len(words)} pieces, {len(set(words))} different, {len(tok.merges)} merges")

start = time.perf_counter()
without = []
for piece in words:
    without += tok._encode_piece(piece)
print(f"no cache:   {time.perf_counter() - start:.2f} s")

start = time.perf_counter()
cached = tok.encode(text)
print(f"with cache: {time.perf_counter() - start:.2f} s")
assert cached == without
