import random
from collections import Counter

from lab.chat import load_tokenizer

tok = load_tokenizer()
pairs = [(a, b) for a in range(10, 100) for b in range(10, 100)]
random.Random(0).shuffle(pairs)
test_pairs, pool = pairs[:300], pairs[300:]  # the generator never writes a test pair


def sums(pool, n, seed):
    """n sums drawn from the pool, as lines `a+b=c`."""
    rng = random.Random(seed)
    return [f"{a}+{b}={a + b}" for a, b in (rng.choice(pool) for _ in range(n))]


def paragraphs(lines, per=8):
    """Generated text in paragraphs of `per` lines, like the books' paragraphs."""
    return ["\n".join(lines[i:i + per]) for i in range(0, len(lines), per)]


lines = sums(pool, 4000, 1)
print(f"{len(pairs):,} pairs: {len(test_pairs)} held out, {len(pool):,} in the generator's pool")
print("a generated paragraph:", repr(paragraphs(lines)[0]))
print("tokens of one line:", [tok.decode([i]) for i in tok.encode(lines[0] + "\n")])
print(f"{len(lines):,} lines: {sum(len(tok.encode(x + chr(10))) for x in lines) / len(lines):.2f} tokens a line;"
      f" {len(set(lines)):,} distinct; the most repeated: {Counter(lines).most_common(1)[0]}")
