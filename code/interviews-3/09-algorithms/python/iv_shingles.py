B, M = 1_000_003, (1 << 61) - 1  # base and a Mersenne prime modulus


def shingles(tokens, k):
    """Hashes of every window of k token ids, by a rolling polynomial hash:
    O(1) per window instead of O(k). Window w0..w(k-1) hashes to
    w0 B^(k-1) + ... + w(k-1), modulo M."""
    if len(tokens) < k:
        return set()
    top, h = pow(B, k - 1, M), 0  # top: the weight of the outgoing token
    for t in tokens[:k]:
        h = (h * B + t) % M
    out = {h}
    for i in range(k, len(tokens)):
        h = ((h - tokens[i - k] * top) * B + tokens[i]) % M
        out.add(h)
    return out


def jaccard(a, b, k=5):
    """Estimated overlap of two documents' k-token shingle sets."""
    sa, sb = shingles(a, k), shingles(b, k)
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0
