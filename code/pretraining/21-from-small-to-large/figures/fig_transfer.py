"""Chart data: held-out loss against peak learning rate at the three sizes (s02), each change's mean effect
at each size with the noise of that mean (s03, s05), and the loss against the master rate at four widths in the
lab's parametrisation and in muP (s10). Everything is read from the captured outputs; writes through
lab.runlog.write_csv."""
import re
from pathlib import Path

from lab.runlog import write_csv

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name
PEAKS = (2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2)
MASTER = (1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2, 6.4e-2)


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()[1:]


def numbers(text):
    return [float(x) for x in re.findall(r"[-+]?\d+\.\d+", text)]


if __name__ == "__main__":
    rows = {r.split()[0]: numbers(r)[:5] for r in lines("s02_peaks")[1:4]}
    write_csv(OUT / "peaks.csv", peak=list(PEAKS), **rows)
    noise = {r.split(":")[0]: numbers(r)[0] for r in lines("s05_floor")[:2]}
    noise["G4"] = noise["G3"]
    effects = [numbers(r[17:]) for r in lines("s03_effects")[1:6]]
    means = {"G1": [sum(e[0:2]) / 2 for e in effects], "G3": [sum(e[2:4]) / 2 for e in effects],
             "G4": [e[4] for e in effects]}
    seeds = {"G1": 2, "G3": 2, "G4": 1}
    write_csv(OUT / "effects.csv", change=[1, 2, 3, 4, 5], **means,
              **{f"{k}_noise": [2 * noise[k] / seeds[k] ** 0.5] * 5 for k in means})
    widths = {f"{r.split()[0]}{r.split()[1]}": numbers(r)[:7] for r in lines("s10_mup")[1:9]}
    write_csv(OUT / "mup.csv", master=list(MASTER), **{k.replace("muP", "mup"): v for k, v in widths.items()})
