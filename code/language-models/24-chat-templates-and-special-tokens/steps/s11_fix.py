import random
import sys
from pathlib import Path

from lab.chat import SPECIALS, load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from inject import Naive  # noqa: E402


def never_special(encode, n=10_000, seed=0):
    """The property: no text, however it is written, encodes to a special id. Returns
    the strings that break it, shortest first."""
    rng = random.Random(seed)
    pieces = [f"<|{name}|>" for name in SPECIALS] + ["<", "|", ">", " ", "user", "x"]
    broken = set()
    for _ in range(n):
        text = "".join(rng.choice(pieces) for _ in range(rng.randrange(1, 12)))
        if max(encode(text), default=0) >= 512:
            broken.add(text)
    return sorted(broken, key=lambda t: (len(t), t))


tok = load_tokenizer()
for name, encode in (("naive encode", Naive(tok).encode), ("chat tokeniser", tok.encode)):
    broken = never_special(encode)
    shortest = f", the shortest {broken[0]!r}" if broken else ""
    print(f"{name:15s} 10,000 strings, {len(broken)} break the property{shortest}")
