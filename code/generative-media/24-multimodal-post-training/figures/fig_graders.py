"""Chart data: each model's mean score from the text grader and its share right by the image
grader, on the balanced probe (s06, s07)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from grading import MODELS, image_scores, replies, text_scores  # noqa: E402
from lab import vlm  # noqa: E402
from post import load  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
tok = vlm.vlm("stage2")[1]
grader = load("eager")
with open(OUT / "graders.csv", "w", encoding="utf8") as f:
    f.write("model,text,image\n")
    for name in MODELS:
        said = replies(load(name), tok)
        text = float(text_scores(grader, tok, said).mean())
        f.write(f"{name},{text:.3f},{100 * float(image_scores(said).mean()):.1f}\n")
