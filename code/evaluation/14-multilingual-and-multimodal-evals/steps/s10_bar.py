from lab.evalstats import mean_ci, paired_diff
from media import DIGITS, as_image, pairs, reader
from tongues import TEMPLATES, polyglot, render, replies

model, tok = polyglot()
test = pairs(600, seed=7)
sums = [("add", tuple(int(DIGITS.target[i]) for i in p)) for p in test]
rows = {lang: [render(s, lang) for s in sums] for lang in TEMPLATES}
for n in (50, 797):                          # two readers, trained on 50 and 797 images
    rows[f"read {n}"] = [as_image(p, reader(n_train=n)) for p in test]
right = {k: [r == t.answer for r, t in zip(replies(model, tok, ts), ts, strict=True)]
         for k, ts in rows.items()}
print("one bar: the same 600 additions, one key, exact match, paired against English text")
for k, r in right.items():
    gap = "" if k == "en" else f"   {paired_diff(r, right['en']).interval.fmt()}"
    print(f"{k:8} {mean_ci(r).fmt()}{gap}")
