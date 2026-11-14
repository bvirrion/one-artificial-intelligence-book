"""Exercise 5: the modality gap against the number of images the reader trained on."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.evalstats import mean_ci  # noqa: E402
from media import as_image, as_text, pairs, reader  # noqa: E402
from tongues import polyglot, replies  # noqa: E402

model, tok = polyglot()
test = pairs(600, seed=7)
text = [as_text(p) for p in test]
print("reader trained on  image score [95% interval]  misread  added wrong, read right")
for n in (25, 50, 100, 200, 400, 797):
    image = [as_image(p, reader(n_train=n)) for p in test]
    wrong = np.array([r != t.answer for r, t in zip(replies(model, tok, image), image,
                                                    strict=True)])
    misread = np.array([t.prompt != i.prompt for t, i in zip(text, image, strict=True)])
    print(f"{n:17d}  {mean_ci(~wrong).fmt():26}  {misread.mean():7.3f}  "
          f"{(wrong & ~misread).mean():23.3f}")
