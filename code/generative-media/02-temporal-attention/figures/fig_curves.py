"""Chart data: median track error against training steps, from scratch, inflated, random init (s07)."""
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


m = load("s07_inflate")
OUT.mkdir(parents=True, exist_ok=True)
names = ("scratch", "inflated", "random_init")
with open(OUT / "curves.csv", "w", encoding="utf8") as f:
    f.write("step," + ",".join(names) + "," + ",".join(f"{n}_square" for n in names) + "\n")
    for rows in zip(*m.curves, strict=True):
        errs = [min(err, 3.15) for _, err, _ in rows]  # an empty frame (inf): at the top of the axis
        shares = [share for _, _, share in rows]
        f.write(f"{rows[0][0]}," + ",".join(f"{e:.3f}" for e in errs) + ","
                + ",".join(f"{s:.3f}" for s in shares) + "\n")
