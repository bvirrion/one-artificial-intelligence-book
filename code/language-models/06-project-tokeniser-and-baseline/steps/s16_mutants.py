import numpy as np
from lab.corpus import load_text
from lab.data import DATA
from lab.tokenizer import PIECE, Tokenizer, _merge
from lab.trainer import split

text = load_text("sample")
tok = Tokenizer.load(DATA / "merges_512.json")
PROBE = "The temperature of the water, in 2 forms.\n\nA cell's energy."
EXPECTED = tok.encode(PROBE)  # in the lab, read from a file written when the merges froze


def acceptance(encode, cut, count):
    """Four tests a tokeniser and split must pass. Return the names of those that fail."""
    failed = []
    if encode(PROBE) != EXPECTED:
        failed.append("stored encoding")
    if tok.decode(encode(text)) != text:
        failed.append("round trip")
    tokens = np.array(encode(text))
    train, val = cut(tokens)
    if len(train) + len(val) != len(tokens) or not np.array_equal(np.concatenate([train, val]), tokens):
        failed.append("split is a partition")
    if count(train, val) != len(train):
        failed.append("counts only train")
    return failed


def encode_leftmost(s):
    out = []
    for piece in PIECE.findall(s):
        ids = list(piece.encode())
        while True:
            pair = next((p for p in zip(ids, ids[1:], strict=False) if p in tok.merges), None)
            if pair is None:
                break
            ids = _merge(ids, pair, tok.merges[pair])
        out += ids
    return out


def encode_stripped(s):
    return tok.encode(" ".join(s.split()))


def bad_cut(tokens):
    train, val = split(tokens)
    return train, tokens[len(train) - 1 :]


def good_count(train, val):
    return len(train)


def leak_count(train, val):
    return len(train) + len(val)


CASES = [
    ("the right one", tok.encode, split, good_count),
    ("merges out of order", encode_leftmost, split, good_count),
    ("whitespace stripped", encode_stripped, split, good_count),
    ("split off by one", tok.encode, bad_cut, good_count),
    ("counts include val", tok.encode, split, leak_count),
]
for name, encode, cut, count in CASES:
    print(f"{name:22} fails: {acceptance(encode, cut, count)}")
