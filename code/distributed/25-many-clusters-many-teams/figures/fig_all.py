"""Write the chart data from the captured outputs: wait, lateness and egress per placement policy (s02, s04), and
the step time against the injected one-way delay (s05), with the line six crossings per step predict."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text().splitlines()[1:]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "placement.csv", "w") as f:
        f.write("policy,wait,late,egress\n")
        for line in lines("s04_placement"):
            pattern = r"(.+?)\s+wait\s+([\d.]+) h, late\s+([\d.]+) h, copying\s+[\d,]+ h, egress \$\s*([\d,]+)"
            label, wait, late, egress = re.match(pattern, line).groups()
            f.write(f"{label},{wait},{late},{egress.replace(',', '')}\n")
    with open(OUT / "delay.csv", "w") as f:
        f.write("delay,step,six\n")
        base = float(re.search(r"the ([\d.]+) ms of no delay", lines("s05_wan")[0]).group(1))
        f.write(f"0,{base},{base}\n")
        for line in lines("s05_wan"):
            delay, step = re.match(r"one-way delay\s+(\d+) ms:\s+([\d.]+) ms", line).groups()
            f.write(f"{delay},{step},{base + 6 * int(delay):.1f}\n")
    print("wrote", OUT)
