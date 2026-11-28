

def split(texts, test_share, rng):
    """Shuffle, split, and drop exact duplicate texts."""
    unique = list(dict.fromkeys(texts))  # deduplicate first: a text lands on one side
    order = rng.permutation(len(unique))
    cut = int(len(unique) * (1 - test_share))
    return [unique[i] for i in order[:cut]], [unique[i] for i in order[cut:]]
