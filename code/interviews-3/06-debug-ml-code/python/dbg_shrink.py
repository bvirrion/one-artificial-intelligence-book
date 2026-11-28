def shrink(case, fails):
    """A smaller list on which fails(...) is still True: drop chunks while it
    keeps failing, halving the chunk size down to single items (delta debugging)."""
    assert fails(case)
    n = max(1, len(case) // 2)
    while True:
        i, shrunk = 0, False
        while i < len(case):
            smaller = case[:i] + case[i + n:]
            if smaller and fails(smaller):
                case, shrunk = smaller, True
            else:
                i += n
        if not shrunk:
            if n == 1:
                return case
            n //= 2
