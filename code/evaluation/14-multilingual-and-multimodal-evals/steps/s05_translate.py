from lab.evalstats import mean_ci
from tongues import FAMILIES, TEMPLATES, items, polyglot, render, replies

model, tok = polyglot()
test = items(600, seed=7)                    # 600 items, nouns the fine-tune never saw
print("the same 600 items in six languages, each graded against its own language's key")
print("lang  score [95% interval]" + "".join(f"{f:>13}" for f in FAMILIES))
for lang in TEMPLATES:
    tasks = [render(item, lang) for item in test]
    right = [r == t.answer for r, t in zip(replies(model, tok, tasks), tasks, strict=True)]
    by = [sum(r for r, t in zip(right, tasks, strict=True) if t.family == f) / 120
          for f in FAMILIES]
    print(f"{lang}    {mean_ci(right).fmt()}" + "".join(f"{s:13.2f}" for s in by))
