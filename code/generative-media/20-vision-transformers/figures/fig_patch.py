"""Chart data: accuracy against patch size, with the tokens per image (s10); the time per step
is measured, and printed only by s10."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import runs  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "patch.csv", "w", encoding="utf8") as f:
    f.write("patch,tokens,mean,where,relation\n")
    for patch in (2, 4, 8):
        model = runs.load("vit", 20_000, patch=patch)[0]
        acc = runs.accuracy(model)
        f.write(f"{patch},{model.vit.cfg.tokens},{acc['mean']:.1f},{acc['where']:.1f},"
                f"{acc['relation']:.1f}\n")
