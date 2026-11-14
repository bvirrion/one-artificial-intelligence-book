"""Exercise 8: the echo and last-word scores with intervals that treat items as independent,
and clustered by the noun asked for."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.evalstats import mean_ci  # noqa: E402
from tongues import TEMPLATES, items, polyglot, render, replies  # noqa: E402

model, tok = polyglot()
test = [it for it in items(600, seed=7) if it[0] in ("echo", "last_word")]
nouns = [args[-1] for _, args in test]              # the noun whose copy is graded
print(f"{len(test)} items, {len(set(nouns))} nouns")
print("lang  independent items        clustered by noun        width ratio")
for lang in TEMPLATES:
    tasks = [render(it, lang) for it in test]
    right = [r == t.answer for r, t in zip(replies(model, tok, tasks), tasks, strict=True)]
    a, b = mean_ci(right), mean_ci(right, clusters=nouns)
    print(f"{lang}    {a.fmt()}   {b.fmt()}   {b.width / a.width:11.2f}")
