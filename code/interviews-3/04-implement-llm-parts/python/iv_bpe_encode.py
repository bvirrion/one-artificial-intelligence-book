from iv_merge_vec import merge_pair


def encode_piece(piece, ranks):
    """BPE encoding of one piece: while some adjacent pair has a merge, apply the
    merge of lowest rank. ranks: (a, b) -> new id; a smaller id is an earlier merge."""
    ids = list(piece.encode("utf8"))
    while len(ids) > 1:
        pairs = set(zip(ids, ids[1:], strict=False))
        best = min(pairs, key=lambda p: ranks.get(p, float("inf")))
        if best not in ranks:
            break  # no pair left that training ever merged
        ids = merge_pair(ids, best, ranks[best]).tolist()
    return ids
