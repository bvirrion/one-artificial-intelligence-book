def encode(texts, vocab):
    """texts: lists of tokens; vocab: list of known tokens, unknown -> 0.
    The lookup table is built once, O(V); each token is then O(1)."""
    index = {}
    for i, t in enumerate(vocab):
        index.setdefault(t, i)  # first occurrence, as list.index gives
    return [[index.get(t, 0) for t in toks] for toks in texts]
