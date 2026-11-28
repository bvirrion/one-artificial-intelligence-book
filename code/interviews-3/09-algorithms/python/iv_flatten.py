def flatten(nested):
    """The leaves of arbitrarily nested lists, left to right, lazily and with an
    explicit stack of iterators: no recursion limit, empty lists skipped."""
    stack = [iter(nested)]
    while stack:
        try:
            x = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        if isinstance(x, list):
            stack.append(iter(x))
        else:
            yield x
