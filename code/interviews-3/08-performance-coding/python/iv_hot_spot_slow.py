def encode(texts, vocab):
    """texts: lists of tokens; vocab: list of known tokens, unknown -> 0."""
    out = []
    for toks in texts:
        ids = []
        for t in toks:
            ids.append(vocab.index(t) if t in vocab else 0)
        out.append(ids)
    return out
