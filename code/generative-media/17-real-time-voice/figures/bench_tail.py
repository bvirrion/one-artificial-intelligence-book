"""Measured data for the delay chart: the end-of-speech-to-first-sound delay of each of s11's
200 turns, cascade and streaming, both with the 800-ms endpoint.

Not run by tools/figdata.sh, as its digits depend on the machine and on its load."""
import os
import platform
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import rt  # noqa: E402
from s11_tail import delays  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rt.warm_up()
    with open(OUT / "measured_tail.csv", "w", encoding="utf8") as f:
        f.write("turn,cascade_ms,streaming_ms\n")
        for i in range(200):
            c = sum(s for _, s in delays(i, 800, False)[0])
            s = sum(s for _, s in delays(i, 800, True)[0])
            f.write(f"{i},{1000 * c:.1f},{1000 * s:.1f}\n")
    (OUT / "measured_tail.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; "
        f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}; torch {torch.__version__};"
        " a shared laptop, other jobs running\n", encoding="utf8")
