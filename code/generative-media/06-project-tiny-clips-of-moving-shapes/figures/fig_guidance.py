"""Chart data: caption agreement and the spread of where objects start against the guidance
weight, 256 clips of the eight seen captions at each weight (as in s06)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_spec import acceptance  # noqa: E402
from s02_data import SEEN  # noqa: E402
from s04_train import generate, load  # noqa: E402
from s06_guidance import spread  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
vae, model, scale = load()
words = [c for c in SEEN for _ in range(32)]
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "guidance.csv", "w", encoding="utf8") as f:
    f.write("weight,agreement,spread\n")
    for weight in (1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0):
        video = generate(vae, model, scale, words, weight=weight)
        f.write(f"{weight},{acceptance(video, words)['agreement']:.4f},"
                f"{spread(video, words, per=32):.4f}\n")
