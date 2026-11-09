"""Write the chart data from the captured outputs: the drift from one process (s11, s12) and the time per step (s13)."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["step,largest,rms"]
    for step, big, rms in re.findall(r"step\s+(\d+): largest (\S+), root mean square (\S+),", out("s11_against_one")):
        rows.append(f"{step},{big},{rms}")
    (OUT / "drift.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    ddp = out("s12_against_ddp").split("DDP against one process:")[1].split("ours against DDP:")[0]
    rows = ["step,largest,rms"]
    for step, big, rms in re.findall(r"step\s+(\d+): largest (\S+), root mean square (\S+),", ddp):
        rows.append(f"{step},{big},{rms}")
    (OUT / "ddp.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    text = out("s13_speed")
    alone = re.search(r"one process: (\S+) ms", text).group(1)
    rows = ["world,ours,ddp", f"1,{alone},nan"]
    for world, ours, ddp_ms in re.findall(r"(\d) ranks: ours (\S+) ms per step, DDP (\S+) ms", text):
        rows.append(f"{world},{ours},{ddp_ms}")
    (OUT / "timing.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
