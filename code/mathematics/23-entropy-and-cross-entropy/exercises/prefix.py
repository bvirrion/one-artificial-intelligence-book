"""Exercise: a code that is not a prefix code, and the parses it allows."""


def is_prefix_code(code):
    words = list(code.values())
    return not any(a != b and b.startswith(a) for a in words for b in words)


def parses(stream, code):
    if not stream:
        return [[]]
    out = []
    for symbol, word in code.items():
        if stream.startswith(word):
            out += [[symbol] + rest for rest in parses(stream[len(word):], code)]
    return out


for code in ({"a": "0", "b": "01", "c": "10"}, {"a": "0", "b": "10", "c": "11"}):
    print(code, "prefix code:", is_prefix_code(code))
    for stream in ("010", "0100"):
        print(f"  {stream}: {[''.join(p) for p in parses(stream, code)]}")
