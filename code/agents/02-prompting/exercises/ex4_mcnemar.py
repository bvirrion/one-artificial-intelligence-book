"""Exercise 4: the comparison of s04 (as trained against a newline after) by McNemar's exact test."""
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path

from lab.evalstats import mcnemar, paired_diff

HERE = Path(__file__).resolve().parents[1]
with redirect_stdout(io.StringIO()):
    s04 = runpy.run_path(str(HERE / "steps" / "s04_paired.py"), run_name="exercise")

if __name__ == "__main__":
    a, b = s04["a"], s04["b"]
    m = mcnemar(a, b)
    both = sum(x == y == 1 for x, y in zip(a, b, strict=True))
    print(f"both right {both}, only as trained {m.b10}, only with the newline {m.b01}, p = {m.p:.2g}")
    print(f"paired z-test: {paired_diff(b, a).interval}, p = {paired_diff(b, a).p:.2g}")
