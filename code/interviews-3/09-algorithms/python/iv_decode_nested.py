def decode(s):
    """Expand k[...] groups, which may nest: 3[ab]2[c] -> abababcc,
    2[a2[b]] -> abbabb. A stack keeps the text and the count outside each
    open bracket; each output character is copied once per bracket around it."""
    stack, cur, k = [], [], 0
    for ch in s:
        if ch.isdigit():
            k = 10 * k + int(ch)  # counts may have several digits
        elif ch == "[":
            stack.append((cur, k))
            cur, k = [], 0
        elif ch == "]":
            outer, times = stack.pop()
            outer.extend(cur * times)  # in place: the outer text is not copied again
            cur = outer
        else:
            cur.append(ch)
    return "".join(cur)
