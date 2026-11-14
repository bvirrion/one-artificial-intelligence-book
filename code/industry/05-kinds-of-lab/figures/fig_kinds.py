"""Exact data for chapter 5's chart: notable models by kind of organisation and year, from Epoch AI's
categorisation (industry only, academia only, both, other)."""
import contextlib
import io
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "industry" / HERE.name


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = step("s04_kinds.py")
    lines = ["year," + ",".join(s["KINDS"])]
    for y, c in sorted(s["by_year"].items()):
        lines.append(f"{y}," + ",".join(str(c[k]) for k in s["KINDS"]))
    (OUT / "kinds.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
