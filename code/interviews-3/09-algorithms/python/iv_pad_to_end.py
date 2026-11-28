def pad_to_end(tokens, pad=0):
    """Move every pad token to the end in place, keeping the order of the rest,
    with O(1) extra memory and one pass. Returns the number of real tokens."""
    write = 0
    for read in range(len(tokens)):
        if tokens[read] != pad:
            tokens[write], tokens[read] = tokens[read], tokens[write]
            write += 1
    return write
