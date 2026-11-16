"""Chart data: the denoiser's loss (mean of each 100 steps) and the acceptance measures of 64
clips of the seen captions drawn every 1,000 steps, from the training run of s04."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s04_train import run  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
result = run("model")
losses = result["losses"]
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "loss.csv", "w", encoding="utf8") as f:
    f.write("step,loss\n")
    for i in range(0, len(losses), 100):
        f.write(f"{i + 100},{sum(losses[i:i + 100]) / 100:.4f}\n")
with open(OUT / "acceptance.csv", "w", encoding="utf8") as f:
    f.write("step,agreement,track,flicker,returns\n")
    for step, _, *a in result["curve"]:
        f.write(f"{step}," + ",".join(f"{v:.4f}" for v in a) + "\n")
