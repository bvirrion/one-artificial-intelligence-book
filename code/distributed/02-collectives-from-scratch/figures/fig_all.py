"""Write the chapter's chart data. Measured charts read the captured outputs, so that they show the printed numbers."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name
WORLD = 4


def table(stem, header):
    """The rows of a printed table that starts after the line beginning with `header`; commas in numbers removed."""
    lines = (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header)) + 1
    rows = []
    for line in lines[start:]:
        parts = line.replace(",", "").split()
        if not parts or not parts[0].isdigit():
            break
        rows.append([float(x) for x in parts])
    return rows


def fitted(stem):
    """The a (seconds per round) and b (seconds per byte) that s16 printed."""
    text = (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")
    a, rate = re.search(r"a = (\d+) microseconds per round, 1 / b = ([\d.]+) MB/s", text).groups()
    return float(a) * 1e-6, 1 / (float(rate) * 1e6)


def model(algo, n, a, b):
    """The cost on the critical path that s16 fitted, in milliseconds, at world 4."""
    if algo == "star":
        rounds, nbytes = 2 * (WORLD - 1), 2 * (WORLD - 1) * n
    elif algo == "doubling":
        rounds, nbytes = 2, 2 * n
    else:
        rounds, nbytes = 2 * (WORLD - 1), 2 * (WORLD - 1) * n / WORLD
    return 1000 * (a * rounds + b * nbytes)


def write(name, header, rows):
    lines = [header] + [",".join(f"{x:.6g}" for x in row) for row in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write("loopback.csv", "bytes,star,doubling,ring", table("s15_loopback", "     bytes"))
    write("throttle.csv", "bytes,star,doubling,ring", table("s16_throttle", "     bytes"))
    a, b = fitted("s16_throttle")
    sizes = [4_000 * 2 ** (k / 4) for k in range(49)]  # 4 kB to 16 MB, four points per doubling
    write("throttle_model.csv", "bytes,star,doubling,ring",
          [[n] + [model(algo, n, a, b) for algo in ("star", "doubling", "ring")] for n in sizes])


if __name__ == "__main__":
    main()
