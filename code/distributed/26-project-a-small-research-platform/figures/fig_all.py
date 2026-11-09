"""Write the chart data from the captured outputs: the nine runs of the sweep by learning rate, their means and
standard errors, and the planted run (s06, s07, s09); and the loss of the untouched and the killed run by step and
attempt (s04, s05)."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text().splitlines()[1:]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "runs.csv", "w") as f:
        f.write("lr,seed,val\n")
        for line in lines("s06_sweep"):
            lr, vals = re.match(r"lr ([\d.]+): validation loss by seed (.+)", line).groups()
            for seed, val in enumerate(vals.split(", ")):
                f.write(f"{lr},{seed},{val}\n")
    with open(OUT / "means.csv", "w") as f:
        f.write("lr,mean,se\n")
        for line in lines("s07_compare")[4:7]:
            lr, mean, se = re.match(r"lr=([\d.]+)\s+n=3  val ([\d.]+) \+- ([\d.]+)", line).groups()
            f.write(f"{lr},{mean},{se}\n")
    with open(OUT / "planted.csv", "w") as f:
        f.write("lr,val\n")
        lr, val = re.match(r"lr=([\d.]+)\s+n=1  val ([\d.]+)", lines("s09_planted")[5]).groups()
        f.write(f"{lr},{val}\n")
    with open(OUT / "kill.csv", "w") as f:
        f.write("step,loss,attempt\n")
        for step, loss in re.findall(r"(\d+): ([\d.]+)", lines("s04_tracking")[0]):
            f.write(f"{step},{loss},0\n")
        for line in lines("s05_kill")[2:]:
            attempt = re.search(r"attempt (\d)", line).group(1)
            for step, loss in re.findall(r"(\d+): ([\d.]+)", line.split(": ", 1)[1]):
                f.write(f"{step},{loss},{attempt}\n")
    print("wrote", OUT)
