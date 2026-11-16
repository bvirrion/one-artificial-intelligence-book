"""Measured data for chapter 3's time chart: one denoiser call, joint against factorised attention,
against the number of frames. Not run by tools/figdata.sh: its digits depend on the machine."""
import os
import platform
import time
from pathlib import Path

import torch
from lab import spacetime

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name


def median_ms(f, repeats=7):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(1000 * (time.perf_counter() - start))
    return sorted(times)[repeats // 2]


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "measured_time.csv").open("w") as f:
        f.write("frames,tokens,joint_ms,factorised_ms\n")
        for frames in (4, 8, 16, 32, 64):
            x, t = torch.randn(1, frames, 3, 16, 16), torch.full((1,), 0.5)
            cells = []
            for name in ("joint", "factorised"):
                model = spacetime.SpacetimeDenoiser(frames=frames, attention=name).eval()
                with torch.no_grad():
                    cells.append(median_ms(lambda model=model, x=x, t=t: model(x, t)))
            f.write(f"{frames},{frames // 2 * 64},{cells[0]:.3f},{cells[1]:.3f}\n")
    (OUT / "measured_time.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; one core by sched_setaffinity; "
        f"torch {torch.__version__}\n", encoding="utf8")


if __name__ == "__main__":
    main()
