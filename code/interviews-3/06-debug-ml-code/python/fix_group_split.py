import numpy as np


def split(user_ids, test_share, rng):
    """Row indices for train and test; users have many rows each."""
    users = rng.permutation(np.unique(user_ids))  # split the users, not the rows
    test_users = users[: int(round(len(users) * test_share))]
    in_test = np.isin(user_ids, test_users)
    return np.flatnonzero(~in_test), np.flatnonzero(in_test)
