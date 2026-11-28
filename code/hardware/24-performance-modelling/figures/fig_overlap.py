"""Writes figdata/hardware/24-performance-modelling/overlap.csv (the step against the overlap
fraction, s06's line) and buckets.csv (s06's three schedules at the overlap they reach). A
model of eight laptops; nothing is timed."""
import contextlib
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
with contextlib.redirect_stdout(io.StringIO()):
    import s06_overlap as s06  # noqa: E402

OUT = HERE.parents[2] / "figdata/hardware/24-performance-modelling"
OUT.mkdir(parents=True, exist_ok=True)
line = [f"{f / 20:.2f},{s06.overlapped(s06.compute, s06.comm, f / 20) * 1e3:.2f}" for f in range(21)]
(OUT / "overlap.csv").write_text("overlap,step\n" + "\n".join(line) + "\n", encoding="utf8")
marks = []
for size in (float("inf"), 1e6, 0):
    step = s06.schedule(size)
    marks.append(f"{(s06.compute + s06.comm - step) / s06.comm:.3f},{step * 1e3:.2f}")
(OUT / "buckets.csv").write_text("overlap,step\n" + "\n".join(marks) + "\n", encoding="utf8")
print(f"{len(line)} points and {len(marks)} schedules written")
