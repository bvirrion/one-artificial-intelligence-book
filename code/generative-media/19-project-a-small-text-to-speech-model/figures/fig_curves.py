"""Chart data: the training curves of the acoustic model, frame and duration losses every 100
steps (the cached run of s04)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s04_run import load  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "curves.csv", "w", encoding="utf8") as f:
    f.write("step,frame,duration\n")
    for step, frame, dur in load()[1]["log"]:
        f.write(f"{step},{frame:.4f},{dur:.4f}\n")
