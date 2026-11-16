"""Chart data: stage 2's accuracy by kind of question on the test scenes, with the image and
with a blank one (s05, s06)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from common import BLANK, accuracy  # noqa: E402
from lab import vlm  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
model, tok, _ = vlm.vlm("stage2")
seen, blind = accuracy(model, tok), accuracy(model, tok, BLANK)
with open(OUT / "blind.csv", "w", encoding="utf8") as f:
    f.write("kind,image,blank\n")
    for k in seen:
        f.write(f"{k},{seen[k]:.1f},{blind[k]:.1f}\n")
