"""Encode the corpus, decode it back, and compare the mean length with the entropy."""
from s05_corpus import bits, frequencies, load
from s06_huffman import huffman


def encode(text, code):
    return "".join(code[c] for c in text)


def decode(stream, code):
    lookup, out, current = {v: k for k, v in code.items()}, [], ""
    for b in stream:
        current += b
        if current in lookup:
            out.append(lookup[current])
            current = ""
    return "".join(out)


if __name__ == "__main__":
    text = load()
    symbols, p = frequencies(text)
    code = huffman(symbols, p)
    stream = encode(text, code)
    print(f"entropy H = {bits(p):.4f}   mean code length = {len(stream) / len(text):.4f}   H + 1 = {bits(p) + 1:.4f}")
    print(f"{len(text)} characters: {8 * len(text)} bits as bytes, {len(stream)} bits coded")
    print("decoded text equals the original:", decode(stream, code) == text)
    print("mean length by the formula:", f"{sum(q * len(code[s]) for s, q in zip(symbols, p, strict=True)):.4f}")
    print("max code length:", max(len(c) for c in code.values()), "  min:", min(len(c) for c in code.values()))
