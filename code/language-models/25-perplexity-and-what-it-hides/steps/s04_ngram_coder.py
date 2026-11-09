import gzip
import lzma
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
from lab.corpus import load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from coder import Decoder, Encoder, from_bytes, quantise, to_bytes  # noqa: E402
from textcoder import CHAPTER, UNIFORM, chapter  # noqa: E402

text, ids = chapter()
ids = ids.tolist()
raw = text.encode("utf8")
print(f"{CHAPTER}: {len(text):,} characters, {len(raw):,} bytes, {len(ids):,} tokens")


def report(name, size):
    print(f"  {name:14s} {size:7,d} bytes  {8 * size / len(text):.3f} bits per character")


report("gzip -9", len(gzip.compress(raw, 9)))
report("xz -9e", len(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)))

corpus = load_corpus()
train = corpus.train.numpy()
counts = np.bincount(train[:-1] * 528 + train[1:], minlength=528 * 528).reshape(528, 528)
table = (counts + 0.1) / (counts.sum(1, keepdims=True) + 0.1 * 528)
cums = [quantise(row) for row in table]

enc = Encoder()
enc.encode(UNIFORM, ids[0])
for before, token in pairwise(ids):
    enc.encode(cums[before], token)
data = len(ids).to_bytes(4, "big") + to_bytes(enc.finish())
report("bigram coder", len(data))

dec = Decoder(from_bytes(data[4:]))
back = [dec.decode(UNIFORM)]
while len(back) < int.from_bytes(data[:4], "big"):
    back.append(dec.decode(cums[back[-1]]))
print(f"decoded text equals the chapter: {corpus.tok.decode(back) == text}")
