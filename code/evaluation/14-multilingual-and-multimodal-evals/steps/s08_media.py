from lab.evalstats import mean_ci
from media import as_image, as_text, pairs, reader
from tongues import polyglot, replies

model, tok = polyglot()
clf = reader(n_train=50)
test = pairs(600, seed=7)                    # 600 additions of two digit images
for name, tasks in (("as text", [as_text(p) for p in test]),
                    ("as images", [as_image(p, clf) for p in test])):
    right = [r == t.answer for r, t in zip(replies(model, tok, tasks), tasks, strict=True)]
    print(f"{name:9}  {mean_ci(right).fmt()}")
