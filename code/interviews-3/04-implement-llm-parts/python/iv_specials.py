import re


def encode_with_specials(text, encode, specials, allowed=frozenset()):
    """Encode text whose special strings (e.g. an end-of-text marker) map to their
    own ids, but only those in `allowed`; any other occurrence is ordinary text."""
    names = sorted((s for s in specials if s in allowed), key=len, reverse=True)
    if not names:
        return encode(text)
    out = []
    pattern = "(" + "|".join(map(re.escape, names)) + ")"  # longest first, escaped
    for i, part in enumerate(re.split(pattern, text)):
        if i % 2:  # re.split puts the captured separators at odd indices
            out.append(specials[part])
        elif part:
            out += encode(part)
    return out
