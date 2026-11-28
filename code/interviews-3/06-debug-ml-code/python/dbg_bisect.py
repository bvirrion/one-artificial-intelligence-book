def first_bad(versions, is_good):
    """Index of the first version for which is_good is False, given that versions[0]
    is good and versions[-1] is bad; about log2(len(versions)) checks."""
    lo, hi = 0, len(versions) - 1  # invariant: lo good, hi bad
    checks = 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        checks += 1
        if is_good(versions[mid]):
            lo = mid
        else:
            hi = mid
    return hi, checks
