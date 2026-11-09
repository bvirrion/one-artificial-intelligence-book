"""Write the chart data from the captured outputs: three policies (s05), the best rate (s06), steps to target (s07) and
the stable limit along a run (s10)."""
import ast
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["batch,fixed,fixed_se,sqrt,sqrt_se,linear,linear_se"]
    for line in out("s05_seeds").splitlines():
        cells = re.findall(r"(\S+) \+- (\S+)", line)
        if len(cells) == 3:
            rows.append(line.split()[0] + "," + ",".join(f"{m},{s}" for m, s in cells))
    (OUT / "policies.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    lines = out("s06_best_lr").splitlines()
    rates = [float(r) for r in lines[1].split()[1:-1]]
    rows = ["batch,best,stable"]
    for line in lines[2:]:
        cells = line.split()
        losses = [float(c) for c in cells[1:-1]]
        stable = max(r for r, v in zip(rates, losses, strict=True) if v == v)
        rows.append(f"{cells[0]},{cells[-1]},{stable}")
    (OUT / "bestrate.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    found = re.findall(r"batch\s+(\d+): steps (\[[^]]*\]), mean\s+(\S+),", out("s07_steps_to_target"))
    first = float(found[0][2])
    rows = ["batch,mean,low,high,perfect"]
    for batch, steps, mean in found:
        steps = ast.literal_eval(steps)
        low, high = min(steps) / first, max(steps) / first
        rows.append(f"{batch},{float(mean) / first:.4f},{low:.4f},{high:.4f},{32 / int(batch):.4f}")
    (OUT / "steps.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    text = out("s10_curvature")
    start = re.search(r"stable below a rate of (\S+)", text).group(1)
    rows = {0: [start] * 3}
    checks = (5, 10, 30, 100)
    for i, line in enumerate(re.findall(r"^\d\.\d\d   .*$", text, re.M)):
        limits = line.split()[-4:]
        for step, value in zip(checks, limits, strict=True):
            rows.setdefault(step, [None] * 3)[i] = value
    csv = ["step,rate025,rate1,rate2"] + [f"{step}," + ",".join(values) for step, values in sorted(rows.items())]
    (OUT / "limits.csv").write_text("\n".join(csv) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
