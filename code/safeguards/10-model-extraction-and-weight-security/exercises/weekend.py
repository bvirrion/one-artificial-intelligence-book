"""Weekend problem: the query-count formula. Queries to recover the width (and the last layer up to a change of
basis) from n = d + 2 prompts, for each API shape, at a price per query that is a stated assumption."""
import math


def queries(shape, d, vocab, k=5, bits=20):
    rows = d + 2  # a little more than d + 1 independent rows
    if shape == "full":
        return rows
    if shape == "topk":
        return rows * math.ceil((vocab - 1) / (k - 1))
    if shape == "argmax":  # greedy token and a logit bias: a binary search per logit, to 2^-bits of the range
        return rows * (vocab - 1) * bits
    raise ValueError(shape)


PRICE = 1e-5  # dollars per query: an assumption for the arithmetic, not any provider's price
for d, vocab in ((128, 528), (4096, 100_000)):
    for shape in ("full", "topk", "argmax"):
        q = queries(shape, d, vocab)
        print(f"d {d:>5}, V {vocab:>7}, {shape:<6}: {q:>16,} queries, ${q * PRICE:>12,.2f}")
