"""Chart data: mean accuracy against the number of training scenes, ViT and CNN, and both with
augmentation at 800 scenes (s05, s06)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import runs  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "sweep.csv", "w", encoding="utf8") as f:
    f.write("scenes,vit,cnn\n")
    for n in (800, 2000, 5000, 20_000):
        v, c = (runs.accuracy(runs.load(kind, n)[0])["mean"] for kind in ("vit", "cnn"))
        f.write(f"{n},{v:.1f},{c:.1f}\n")
with open(OUT / "augment.csv", "w", encoding="utf8") as f:
    f.write("scenes,vit,cnn\n")
    v, c = (runs.accuracy(runs.load(kind, 800, True)[0])["mean"] for kind in ("vit", "cnn"))
    f.write(f"800,{v:.1f},{c:.1f}\n")
