

def split(texts, test_share, rng):
    """Shuffle, split, and drop exact duplicate texts."""
    order = rng.permutation(len(texts))
    cut = int(len(texts) * (1 - test_share))
    train = list(dict.fromkeys(texts[i] for i in order[:cut]))
    test = list(dict.fromkeys(texts[i] for i in order[cut:]))
    return train, test
