# code points tokenisers get wrong: accents, a combining mark, CJK, emoji, a
# zero-width joiner, a byte-order mark, Devanagari, and runs of whitespace
POOL = list("aZ09 .,'\n\t") + ["  ", "\r\n", "e" + chr(0x301)] + [
    chr(c) for c in (0xE9, 0xDF, 0x4E2D, 0x6587, 0x1F600, 0xFEFF, 0x915, 0x94D)
] + [chr(0x1F469) + chr(0x200D) + chr(0x1F4BB)]  # a three-code-point emoji


def random_text(rng, n):
    return "".join(rng.choice(POOL) for _ in range(n))


def roundtrip_failures(tok, rng, cases=200, max_len=40):
    """Texts on which decode(encode(t)) != t or an id leaves the vocabulary."""
    bad = []
    for _ in range(cases):
        text = random_text(rng, int(rng.integers(0, max_len)))
        ids = tok.encode(text)
        if tok.decode(ids) != text or any(not 0 <= i < tok.vocab_size for i in ids):
            bad.append(text)
    return bad
