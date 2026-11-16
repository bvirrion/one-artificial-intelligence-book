"""Multiply-adds of one recommendation from the chapter's transformer, recomputed from
scratch on every new item or with the keys and values of the earlier items kept."""
import skit as K
from seqrec import LENGTH  # importable once skit has set the path

d, layers, T, V = K.CONFIG["d"], K.CONFIG["layers"], LENGTH - 1, K.vocab.size


def block(t, ctx):
    """One block at t new positions attending over ctx positions: q, k, v and output
    projections, the scores and the weighted sum, and the 4d feed-forward layer."""
    return t * (4 * d * d) + 2 * t * ctx * d + t * (8 * d * d)


full = layers * sum(block(1, c) for c in range(1, T + 1)) + T * d * V
last = layers * block(1, T) + d * V  # one new position, with the earlier ones cached
print(f"d = {d}, {layers} blocks, {T} positions, {V:,} output tokens")
print(f"from scratch, every position and its logits: {full:,} multiply-adds")
print(f"the last position only, from scratch:         "
      f"{layers * sum(block(1, c) for c in range(1, T + 1)) + d * V:,}")
print(f"the last position, earlier keys and values kept: {last:,}")
print(f"the output layer's share of that: {d * V / last:.1%}")
print(f"item transitions: one row of {K.world.n_items:,} counts, read, no multiply-adds")
