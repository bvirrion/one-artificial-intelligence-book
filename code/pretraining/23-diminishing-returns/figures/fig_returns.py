"""Chart data: the marginal value under both forms with its interval and the measured gains between sweep optima
(s02, s03); each domain's optimum at the three budgets (s06); G3's nine lengths with the one-slope and one-break
fits, to 2^21 and to all (s04); and each change of s08 in doublings. Writes through lab.runlog.write_csv."""
import re
from pathlib import Path

import numpy as np
from lab.runlog import write_csv
from lab.scaling import C1, GRIDS, bootstrap_law, budget_of, isoflop_minimum, marginal_value, pool, run_point
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()[1:]


def numbers(text):
    return [float(x) for x in re.findall(r"[-+]?\d+\.\d+(?:e[-+]\d+)?", text)]


def one(s, x):
    return s[0] + np.exp(s[1] - s[2] * x)


def broken(s, x):
    return s[0] + np.exp(s[1] - s[2] * x) * (1 + np.exp((x - s[4]) / s[5])) ** (-s[3] * s[5])


FORMS = {"one": (one, [1.0, 2.0, 0.2], ([0, -10, 0], [4, 30, 3])),
         "break": (broken, [1.0, 2.0, 0.1, 0.3, 13.0, 0.5], ([0, -10, -1, -3, 9, 0.05], [4, 30, 3, 3, 18, 3]))}


if __name__ == "__main__":
    rows = pool() + [run_point(p) for p in GRIDS["next"]]
    budgets = list(np.geomspace(3e11, 8e13, 17))
    cols = {}
    for form in ("hoffmann", "kaplan"):
        mv = marginal_value(bootstrap_law(rows, form, n=200, seed=0), budgets)
        for k in ("gain", "low", "high"):
            cols[f"{form}_{k}"] = [m[k] for m in mv]
    write_csv(OUT / "doubling.csv", budget=budgets, **cols)
    optima = []
    for name, C in (("budget", C1), ("budget4", 4 * C1), ("budget16", 16 * C1)):
        P, D, loss = isoflop_minimum([run_point(p) for p in GRIDS[name]], C)
        optima.append((6 * P * D, loss))
    mids = [np.sqrt(a[0] * b[0]) for a, b in zip(optima, optima[1:], strict=False)]
    gains = [(a[1] - b[1]) / np.log2(b[0] / a[0]) for a, b in zip(optima, optima[1:], strict=False)]
    g4 = [run_point(GRIDS["core"][8]), run_point(GRIDS["longer"][1])]
    write_csv(OUT / "measured.csv", budget=mids, gain=gains)
    write_csv(OUT / "fixed.csv", budget=[np.sqrt(budget_of(g4[0]) * budget_of(g4[1]))],
              gain=[g4[0]["held_out"] - g4[1]["held_out"]])
    dom = {r.split()[0]: numbers(r)[:3] for r in lines("s06_domains")[1:8]}
    write_csv(OUT / "domains.csv", budget=[1, 4, 16], **dom)
    measured = numbers(lines("s04_break")[3].split(" at ")[0])
    x = np.log([2.0**k for k in range(16, 25)])
    fine = np.linspace(x[0], x[-1], 60)
    fits = {}
    for name, (f, start, bounds) in FORMS.items():
        for tag, n in (("all", 9), ("early", 6)):
            s = least_squares(lambda p, n=n, f=f: f(p, x[:n]) - measured[:n], start, bounds=bounds).x
            fits[f"{name}_{tag}"] = list(f(s, fine))
    write_csv(OUT / "g3fits.csv", tokens=list(np.exp(fine)), **fits)
    write_csv(OUT / "g3.csv", tokens=list(np.exp(x)), loss=measured)
    change = [r for r in lines("s08_alternative")[3:12]]
    names = [r[:18].strip() for r in change]
    net = [numbers(r[18:])[-2:] for r in change]
    write_csv(OUT / "changes.csv", y=list(range(len(names), 0, -1)), floor=[n[0] for n in net],
              kaplan=[n[1] for n in net], mid=[(n[0] + n[1]) / 2 for n in net])
    print("\n".join(f"{i}: {n}" for i, n in zip(range(len(names), 0, -1), names, strict=True)))
