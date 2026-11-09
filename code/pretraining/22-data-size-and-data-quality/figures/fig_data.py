"""Chart data: the cost of repetition at three sizes (s02), the cost of each junk share by class with the
shorter clean runs (s04), the factorial's effects with two standard errors (s08), and the clean, shorter clean
and dirty runs at five lengths (s09). Everything is read from the captured outputs; writes through
lab.runlog.write_csv."""
import re
from pathlib import Path

from lab.runlog import write_csv

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()[1:]


def numbers(text):
    return [float(x) for x in re.findall(r"[-+]?\d+\.\d+", text)]


if __name__ == "__main__":
    rows = {r.split()[0]: numbers(r)[1:7] for r in lines("s02_sizes")[1:4]}
    write_csv(OUT / "repeats.csv", passes=[32, 16, 8, 4, 2, 1], **rows)
    junk = lines("s04_junk")  # the cost, mean of two runs, is the third number of a row
    held = {kind: [0.0] + [numbers(r)[2] for r in junk if r.startswith(kind)] for kind in ("random", "salad", "spam")}
    budget = [0.0] + [numbers(r)[2] for r in junk if r.endswith("(shorter run)")]
    write_csv(OUT / "junk.csv", share=[0, 30, 60], **held, budget=budget)
    se = numbers(lines("s08_factorial")[0])[1]
    effects = [numbers(r.split("(")[0])[-1] for r in lines("s08_factorial")[1:8]]
    write_csv(OUT / "factorial.csv", effect=list(range(1, len(effects) + 1)), value=effects,
              bar=[2 * se] * len(effects))
    shift = [r.split() for r in lines("s09_shift")[1:]]
    write_csv(OUT / "shift.csv", tokens=[int(r[0].replace(",", "")) for r in shift],
              **{name: [float(r[i]) for r in shift] for i, name in ((1, "clean"), (2, "short"), (3, "random"),
                                                                     (4, "spam"))})
