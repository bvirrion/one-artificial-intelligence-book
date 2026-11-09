"""Chart data: calls against N for the three solvers."""
import contextlib
import importlib.util
import io
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)


def load(step):
    spec = importlib.util.spec_from_file_location(step, HERE / "steps" / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


solvers = [load(s).solve for s in ("s11_queens", "s12_forward", "s13_smallest")]
with open(OUT / "queens.csv", "w", encoding="utf8") as f:
    f.write("n,plain,forward,smallest\n")
    for n in (4, 6, 8, 10, 12, 14, 16, 18, 20, 24):
        f.write(f"{n}," + ",".join(str(solve(n)[1]) for solve in solvers) + "\n")
