"""Chart data: mean accuracy on the image questions and on the spoken ones, for the two
specialists and the shared model with adapters of rank 8 and 32 (s03-s05)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from shared import accuracy, image_test, load, speech_test  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
rows = []
for label, name, rank in (("specialist", None, 8), ("shared r8", "shared-50", 8),
                          ("shared r32", "shared-50", 32)):
    if name is None:
        image, tok, _ = load("image")
        audio, _, _ = load("audio")
    else:
        image, tok, _ = load(name, rank)
        audio = image
    rows.append((label, accuracy(image, tok, image_test(tok))["mean"],
                 accuracy(audio, tok, speech_test(tok))["mean"]))
with open(OUT / "media.csv", "w", encoding="utf8") as f:
    f.write("system,images,speech\n")
    for label, im, sp in rows:
        f.write(f"{label},{im:.1f},{sp:.1f}\n")
