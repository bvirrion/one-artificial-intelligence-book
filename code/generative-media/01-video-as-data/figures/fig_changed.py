"""Chart data: share of changed pixels per frame, original clip against shuffled frames (s03)."""
import contextlib
import importlib.util
import io
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name


def load(step):
    spec = importlib.util.spec_from_file_location(step, HERE / "steps" / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


m = load("s03_shuffle")
original, shuffled = m.changed(m.video), m.changed(m.shuffled)
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "changed.csv", "w", encoding="utf8") as f:
    f.write("frame,original,shuffled\n")
    for t, (a, b) in enumerate(zip(original, shuffled, strict=True), start=1):
        f.write(f"{t},{a:.4f},{b:.4f}\n")
