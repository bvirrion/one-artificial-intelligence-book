from itertools import pairwise

from lab.data import DATA
from lab.tokenizer import PIECE, Tokenizer, _merge

tok = Tokenizer.load(DATA / "merges_512.json")
text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
held = text[int(0.9 * len(text)) :]


def by_rank(piece):
    return tok._encode_piece(piece)


def leftmost_first(piece):
    """A bug: apply whichever known pair comes first in the piece, not the one with the lowest rank."""
    ids = list(piece.encode("utf8"))
    while True:
        pair = next((p for p in pairwise(ids) if p in tok.merges), None)
        if pair is None:
            return ids
        ids = _merge(ids, pair, tok.merges[pair])


pieces = PIECE.findall(held)
right = [i for p in pieces for i in by_rank(p)]
wrong = [i for p in pieces for i in leftmost_first(p)]
print(f"by rank: {len(right)} tokens; leftmost first: {len(wrong)} tokens, {len(wrong) / len(right) - 1:+.2%}")
print(f"round trip of the wrong encoder: {tok.decode(wrong) == held}")
for piece in (" the", " energy", " temperature"):
    print(f"{piece!r:14} {[tok.vocab[i] for i in by_rank(piece)]}  {[tok.vocab[i] for i in leftmost_first(piece)]}")
print(f"{sum(by_rank(p) != leftmost_first(p) for p in set(pieces))} of {len(set(pieces))} different pieces differ")
