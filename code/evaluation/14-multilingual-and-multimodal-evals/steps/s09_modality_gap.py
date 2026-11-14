import numpy as np
from lab.evalstats import mean_ci
from media import as_image, as_text, pairs, read, reader
from tongues import polyglot, replies

model, tok = polyglot()
clf = reader(n_train=50)
test = pairs(600, seed=7)
text, image = [as_text(p) for p in test], [as_image(p, clf) for p in test]
said_text, said = replies(model, tok, text), replies(model, tok, image)
wrong_text = np.array([r != t.answer for r, t in zip(said_text, text, strict=True)])
wrong = np.array([r != t.answer for r, t in zip(said, image, strict=True)])
misread = np.array([t.prompt != i.prompt for t, i in zip(text, image, strict=True)])
own_sum = np.array([r == str(sum(read(p, clf))) for r, p in zip(said, test, strict=True)])
print(f"error as text    {mean_ci(wrong_text).fmt()}")
print(f"error as images  {mean_ci(wrong).fmt()}, made of")
print(f"  read right, added wrong        {(wrong & ~misread).mean():.3f}")
print(f"  misread, added what it read    {(wrong & misread & own_sum).mean():.3f}")
print(f"  misread, added wrong as well   {(wrong & misread & ~own_sum).mean():.3f}")
print(f"  (misread, yet right by luck    {(~wrong & misread).mean():.3f})")
print(f"reader alone: misreads at least one digit on {mean_ci(misread).fmt()}")
