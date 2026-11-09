"""The addition task: lines a+b=c, operands of 1 to 5 digits drawn uniformly by length,
written three ways. "plain": as in text, one id per digit (its byte). "padded": every number
written with 6 digits, leading zeros added, one id per digit. "pairs": padded, but each pair
of digits is one id, from 300 to 399. The other symbols are their bytes."""
import random

PLUS, EQUALS, NEWLINE = ord("+"), ord("="), ord("\n")


def problem(rng, digits):
    low = 10 ** (digits - 1) if digits > 1 else 0
    return rng.randrange(low, 10**digits), rng.randrange(low, 10**digits)


def written(n, form):
    return str(n) if form == "plain" else f"{n:06d}"


def number(n, form):
    text = written(n, form)
    if form == "pairs":
        return [300 + int(text[i : i + 2]) for i in range(0, 6, 2)]
    return [ord(c) for c in text]


def line(a, b, form, answer=True):
    ids = number(a, form) + [PLUS] + number(b, form) + [EQUALS]
    return ids + number(a + b, form) + [NEWLINE] if answer else ids


def text_of(ids):
    """The digits back from ids of any form."""
    return "".join(f"{i - 300:02d}" if i >= 300 else chr(i) for i in ids)


def stream(n, form, seed):
    """n problems, lengths 1 to 5 digits, as one id list."""
    rng, out = random.Random(seed), []
    for _ in range(n):
        out += line(*problem(rng, rng.randint(1, 5)), form)
    return out


def tests(digits, n=200, seed=99):
    rng = random.Random(seed + digits)
    return [problem(rng, digits) for _ in range(n)]
