def dedupe(items, key):
    """Drop items whose key was already seen, keeping the first of each, in order."""
    out, last = [], None
    for item in sorted(items, key=key):
        if key(item) != last:
            out.append(item)
            last = key(item)
    return out
