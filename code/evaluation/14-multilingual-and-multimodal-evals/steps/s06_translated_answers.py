from lab.evalstats import mean_ci
from tongues import TEMPLATES, items, polyglot, render, replies

model, tok = polyglot()
test = items(600, seed=7)
english = [render(item, "en").answer for item in test]
print("translated items graded two ways: against the English key, and against the key")
print("translated with the item; 'in English' counts replies that are the English answer")
print("lang  English key            own key                differ  in English")
for lang in list(TEMPLATES)[1:]:
    tasks = [render(item, lang) for item in test]
    said = replies(model, tok, tasks)
    to_en = [r == e for r, e in zip(said, english, strict=True)]
    to_own = [r == t.answer for r, t in zip(said, tasks, strict=True)]
    differ = [t.answer != e for t, e in zip(tasks, english, strict=True)]
    leak = sum(r == e and d for r, e, d in zip(said, english, differ, strict=True))
    print(f"{lang}    {mean_ci(to_en).fmt()}   {mean_ci(to_own).fmt()}   "
          f"{sum(differ):6d}  {leak:10d}")
