def weighted_median(values, weights):
    """The smallest value v such that the weights of values <= v reach half the
    total: the point that minimises the weighted sum of absolute deviations.
    Sort once, then walk: O(n log n)."""
    pairs = sorted(zip(values, weights, strict=True))
    half, run = sum(weights) / 2, 0.0
    for v, w in pairs:
        run += w
        if run >= half:
            return v
    raise ValueError("no values")
