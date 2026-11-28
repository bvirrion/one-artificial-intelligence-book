def three_way(items, key):
    """Reorder items in place so that key 0 comes first, then 1, then 2, in one
    pass with O(1) extra memory. Not stable."""
    lo, mid, hi = 0, 0, len(items) - 1
    while mid <= hi:
        k = key(items[mid])
        if k == 0:
            items[lo], items[mid] = items[mid], items[lo]
            lo, mid = lo + 1, mid + 1
        elif k == 2:
            items[mid], items[hi] = items[hi], items[mid]
            hi -= 1  # mid stays: the item just swapped in is not yet examined
        else:
            mid += 1
    return items
