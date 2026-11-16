"""Exercise: an exact search finds no held-out sentence in the training text. Search for
shorter runs instead: how many held-out sentences share a run of 6 or of 10 words with it?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import reread  # noqa: E402
from lab.corpus import load_documents  # noqa: E402


def runs(words, n):
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


train = [t.split() for _, _, t in load_documents("base", split="train")]
held = reread.sentences("val")
for n in (6, 10):
    seen = set().union(*(runs(w, n) for w in train))
    shared = sum(bool(runs(s.split(), n) & seen) for s in held)
    print(f"runs of {n:2d} words: {shared} of {len(held)} held-out sentences share one")
