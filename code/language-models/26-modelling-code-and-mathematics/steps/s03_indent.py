import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path

from lab.chat import load_tokenizer
from lab.tokenizer import PIECE, Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from codedata import split  # noqa: E402
from harness import record  # noqa: E402

held = split()[1]
print(PIECE.findall("    if x:\n        return x\n    y = x"))

pieces = PIECE.findall(held)
runs = [p for p in pieces if "\n" in p and not p.strip()]
print(f"validation: {len(pieces):,} pieces, {len(runs):,} whitespace runs with a newline, "
      f"{len(set(runs))} different ones")
prose = load_tokenizer()
code = Tokenizer([tuple(pair) for pair in record("code", tokeniser="code")["merges"]])
for name, tok in (("prose", prose), ("code", code)):
    tokens = sum(len(tok.encode(run)) for run in runs)
    print(f"{name} merges: {tokens / len(runs):.2f} tokens per run")

words = Counter(p for p in pieces if p.strip().isalpha())
bare = {p for p in words if not p.startswith(" ")}
both = {p for p in bare if " " + p in words}
print(f"words: {len(words):,} different pieces, {len(bare):,} without a space in front")
print(f"{len(both):,} come in both forms, e.g. {sorted(both)[-3:]}")
after = Counter("space" if p.startswith(" ") else "indent" if not q.strip() else "symbol"
                for q, p in pairwise(pieces) if p.strip().isalpha())
total = sum(after.values())
print("word pieces by what comes before: "
      + ", ".join(f"{key} {n / total:.3f}" for key, n in after.most_common()))
