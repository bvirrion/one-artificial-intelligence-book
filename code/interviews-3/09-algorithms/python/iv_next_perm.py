def next_permutation(a):
    """Rearrange a in place into the next permutation in lexicographic order;
    return False (and leave a sorted) after the last one. Handles repeats."""
    i = len(a) - 2
    while i >= 0 and a[i] >= a[i + 1]:
        i -= 1  # a[i + 1:] is the longest non-increasing suffix
    if i >= 0:
        j = len(a) - 1
        while a[j] <= a[i]:
            j -= 1  # the rightmost element larger than a[i]
        a[i], a[j] = a[j], a[i]
    a[i + 1:] = reversed(a[i + 1:])
    return i >= 0
