"""Chart data from the captured outputs: domain autocorrelation against buffer size, the share of code read and the
held-out losses over the two mixed runs, and held-out loss against the weight of code with the fitted law.

It reads outputs/s06_buffer.txt, s07_shuffled.txt, s09_ran_out.txt, s10_cycle.txt and s12_law.txt, so it reruns
nothing.
"""
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name


def rows(step, first_word):
    """The rows of numbers of a captured table, after the line that starts with first_word."""
    lines = (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.split()[:1] == [first_word])
    out = []
    for line in lines[start + 1:]:
        fields = line.replace(",", "").split()
        if not fields or not all(re.fullmatch(r"-?[0-9.]+", f) for f in fields):
            break
        out.append([float(f) for f in fields])
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    order, shuffled = rows("s06_buffer", "buffer"), rows("s07_shuffled", "buffer")
    with open(OUT / "buffer.csv", "w", encoding="utf8") as f:
        f.write("buffer,inorder,shuffled\n")
        for a, b in zip(order, shuffled, strict=True):
            f.write(f"{a[0]:.0f},{a[1]:.3f},{b[1]:.3f}\n")
    broken, fixed = rows("s09_ran_out", "step"), rows("s10_cycle", "step")
    with open(OUT / "runs.csv", "w", encoding="utf8") as f:
        f.write("step,readbroken,readfixed,codebroken,codefixed,booksbroken,booksfixed\n")
        for a, b in zip(broken, fixed, strict=True):
            f.write(f"{a[0]:.0f},{a[1]:.3f},{b[1]:.3f},{a[-1]:.3f},{b[-1]:.3f},"
                    f"{np.mean(a[3:-1]):.3f},{np.mean(b[3:-1]):.3f}\n")
    text = (HERE / "outputs" / "s12_law.txt").read_text(encoding="utf8")
    points = re.findall(r"code weight ([0-9.]+): code ([0-9.]+), the six book domains ([0-9.]+)", text)
    with open(OUT / "law.csv", "w", encoding="utf8") as f:
        f.write("weight,code,books\n")
        for w, code, books in sorted(points, key=lambda p: float(p[0])):
            f.write(f"{w},{code},{books}\n")
    fits = {(label, name): (float(c), float(sign + k), float(t)) for label, name, c, sign, k, t in re.findall(
        r"(five points|without 0\.0), (code|books): L\(w\) = ([0-9.]+) ([+-]) ([0-9.]+) exp\((-?[0-9.]+) w\)", text)}
    with open(OUT / "lawfit.csv", "w", encoding="utf8") as f:
        f.write("weight,codefive,booksfive,codefour,booksfour\n")
        for w in np.linspace(0, 0.45, 46):
            keys = [(label, name) for label in ("five points", "without 0.0") for name in ("code", "books")]
            values = [fits[key][0] + fits[key][1] * np.exp(fits[key][2] * w) for key in keys]
            f.write(f"{w:.3f}," + ",".join(f"{v:.4f}" for v in values) + "\n")


if __name__ == "__main__":
    main()
