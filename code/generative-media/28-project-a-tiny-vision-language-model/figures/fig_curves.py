"""Chart data: the training loss of stage 1 (captions) and stage 2 (questions, with replay),
every 50 steps (s04, s05)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from tiny import trained  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
step_file = HERE / "steps" / "tiny.py"
for name in ("stage1", "stage2"):
    with open(OUT / f"{name}.csv", "w", encoding="utf8") as f:
        f.write("step,loss\n")
        for step, loss in trained(step_file, name)["log"]:
            f.write(f"{step},{loss:.3f}\n")
