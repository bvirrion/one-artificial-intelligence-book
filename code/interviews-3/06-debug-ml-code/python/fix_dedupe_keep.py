def dedupe(items, key):
    """Drop items whose key was already seen, keeping the first of each, in order."""
    out, seen = [], set()
    for item in items:  # the original order, and a set of every key seen
        if key(item) not in seen:
            out.append(item)
            seen.add(key(item))
    return out
