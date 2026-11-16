"""Chart data: prediction error per frame, from the true frame before and from predictions (s08)."""
import contextlib
import importlib.util
import io
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name

spec = importlib.util.spec_from_file_location("s08", HERE / "steps" / "s08_drift.py")
m = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(m)
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "drift.csv", "w", encoding="utf8") as f:
    f.write("frame,closed,open\n")
    for t, (a, b) in enumerate(zip(m.closed, m.open_loop, strict=True), start=1):
        f.write(f"{t},{a:.3f},{b:.3f}\n")
