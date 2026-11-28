import numpy as np

IGNORE = -100


def collate(chats, max_len, pad):
    """chats: list of (ids, is_assistant) per conversation. Keep at most max_len
    tokens, cutting from the left so the last answer survives; shift; mask every
    target that is not the assistant's; right-pad to the longest row."""
    rows = []
    for ids, mine in chats:
        ids, mine = np.asarray(ids)[-max_len:], np.asarray(mine, dtype=bool)[-max_len:]
        y = ids[1:].copy()
        y[~mine[1:]] = IGNORE
        rows.append((ids[:-1], y))
    L = max(len(x) for x, _ in rows)
    X = np.full((len(rows), L), pad)
    Y = np.full((len(rows), L), IGNORE)
    M = np.zeros((len(rows), L), dtype=bool)
    for i, (x, y) in enumerate(rows):
        X[i, : len(x)], Y[i, : len(y)], M[i, : len(x)] = x, y, True
    return X, Y, M
