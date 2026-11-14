"""Write the chart data of ch. 14: the eight languages' loss in three units, relative to
English (s03); the translated items graded against two keys (s06); the error on 600 additions
as text and through two image readers, split into reading and adding (s09's split)."""
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/14-multilingual-and-multimodal-evals"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "steps"))
from media import as_image, as_text, pairs, reader  # noqa: E402
from tongues import polyglot, replies  # noqa: E402

text = (HERE / "outputs/s03_per_char.txt").read_text()
rows = re.findall(r"^(\w\w) +([\d.]+) +([\d.]+) +(\d+)$", text, re.M)
en = [float(v) for v in rows[0][1:]]
(OUT / "units.csv").write_text("x,lang,token,character,paragraph\n" + "".join(
    f"{i},{lang},{float(a) / en[0]:.3f},{float(b) / en[1]:.3f},{float(c) / en[2]:.3f}\n"
    for i, (lang, a, b, c) in enumerate(rows)))

text = (HERE / "outputs/s06_translated_answers.txt").read_text()
rows = re.findall(r"^(\w\w) +([\d.]+) \[[^]]+\] +([\d.]+) \[", text, re.M)
(OUT / "keys.csv").write_text("x,lang,english,own\n" + "".join(
    f"{i},{lang},{a},{b}\n" for i, (lang, a, b) in enumerate(rows)))

model, tok = polyglot()
test = pairs(600, seed=7)
plain = [as_text(p) for p in test]
lines = []
for i, (name, clf) in enumerate((("text", None), ("read 50", reader(50)),
                                  ("read 797", reader(797)))):
    tasks = plain if clf is None else [as_image(p, clf) for p in test]
    wrong = np.array([r != t.answer for r, t in zip(replies(model, tok, tasks), tasks,
                                                    strict=True)])
    misread = np.array([t.prompt != p.prompt for t, p in zip(tasks, plain, strict=True)])
    lines.append(f"{i},{name},{(wrong & ~misread).mean():.4f},{(wrong & misread).mean():.4f}\n")
(OUT / "modality.csv").write_text("x,medium,adding,reading\n" + "".join(lines))
