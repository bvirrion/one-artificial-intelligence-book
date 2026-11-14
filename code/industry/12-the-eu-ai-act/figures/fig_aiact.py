"""Exact data for chapter 12's chart: each of chapter 4's models' compute, stated and estimated
by the guidelines' methods, against the 10^25 presumption."""
import contextlib
import csv
import io
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "industry" / HERE.name


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def write(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    est = step("s04_estimate.py")
    by_model = {r["model"]: est["estimates"](r) for r in load("gpai_estimation.csv")}
    write("stated.csv", ["y,model,flop"] + [
        f"{i},{r['model']},{r['stated_flop']}"
        for i, r in enumerate(reversed(load("models.csv"))) if r["stated_flop"]])
    names = [r["model"] for r in reversed(load("models.csv"))]
    for kind in ("hardware", "6PD"):
        write(f"est_{kind.lower()}.csv", ["y,flop"] + [
            f"{names.index(model)},{c:.4g}" for model, values in by_model.items()
            for method, c in values.items() if method.startswith(kind)])
    band = ["flop,y"]
    for model, values in by_model.items():
        y = names.index(model)
        band += [f"{min(values.values()):.4g},{y}", f"{max(values.values()):.4g},{y}", ""]
    write("band.csv", band)


if __name__ == "__main__":
    main()
