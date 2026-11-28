

def split(user_ids, test_share, rng):
    """Row indices for train and test; users have many rows each."""
    order = rng.permutation(len(user_ids))
    cut = int(len(order) * (1 - test_share))
    return order[:cut], order[cut:]
