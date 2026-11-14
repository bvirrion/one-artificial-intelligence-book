"""Exact data for chapter 2's charts: the winning and runner-up top-5 error of each ILSVRC year on
the provided data, and the accuracy of both digit classifiers against training-set size."""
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
    s = step("s05_fixed.py")
    places = {}
    for r in s["rows"]:
        if r["outside_data"] == "no":
            places.setdefault(r["year"], {})[r["place"]] = 100 * r["top5"]
    lines = ["year,first,second"] + [f"{y},{p['1']:.3f},{p['2']:.3f}" for y, p in sorted(places.items())]
    (OUT / "ilsvrc.csv").write_text("\n".join(lines) + "\n")
    c = step("s02_curve.py")
    lines = ["n,stat,hand"] + [f"{n},{100 * a:.2f},{100 * c['hand']:.2f}"
                               for n, a in zip(c["sizes"], c["curve"], strict=True)]
    (OUT / "curve.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
