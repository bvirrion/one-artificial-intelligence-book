"""Exercise 7: first letters graded exactly and after stripping accents and case; and the
nouns behind the misses."""
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from tongues import TEMPLATES, items, polyglot, render, replies  # noqa: E402


def plain(text):
    """NFKD, combining marks dropped, lower case: 'Île' and 'ile' become equal."""
    return "".join(c for c in unicodedata.normalize("NFKD", text)
                   if not unicodedata.combining(c)).lower()


model, tok = polyglot()
test = [it for it in items(600, seed=7) if it[0] == "first_letter"]
print(f"{len(test)} first-letter items per language")
print("lang  exact  stripped  misses by noun (noun: key -> reply x count)")
for lang in TEMPLATES:
    tasks = [render(it, lang) for it in test]
    said = replies(model, tok, tasks)
    exact = sum(r == t.answer for r, t in zip(said, tasks, strict=True)) / len(tasks)
    loose = sum(plain(r) == plain(t.answer) for r, t in zip(said, tasks, strict=True))
    misses = Counter((t.prompt.split()[-1], t.answer, r)
                     for r, t in zip(said, tasks, strict=True) if r != t.answer)
    print(f"{lang}    {exact:.3f}  {loose / len(tasks):8.3f}  "
          + ", ".join(f"{w}: {a} -> {r} x{k}" for (w, a, r), k in misses.most_common()))
