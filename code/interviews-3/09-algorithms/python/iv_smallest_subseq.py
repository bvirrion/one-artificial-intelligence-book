def drop_k(tokens, k):
    """The lexicographically smallest list left after deleting exactly k items
    (order kept). A stack: while the next item is smaller than the top and
    deletions remain, delete the top. Leftover deletions come off the end."""
    stack = []
    for t in tokens:
        while k and stack and stack[-1] > t:
            stack.pop()
            k -= 1
        stack.append(t)
    return stack[:len(stack) - k]  # a non-decreasing tail: drop its largest
