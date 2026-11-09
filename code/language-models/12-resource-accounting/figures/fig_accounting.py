"""Chart data from the outputs: parameter shares against d, predicted against measured step times, intensity."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "language-models" / HERE.name


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()


def write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for line in lines("s02_components")[2:]:
        d, _, ends, attention, ff, other = line.split()
        rows.append([int(d)] + [float(x.rstrip("%")) for x in (ends, attention, ff, other)])
    write("shares.csv", ["d", "ends", "attention", "ff", "other"], rows)
    rows = []
    for line in lines("s07_predict")[3:]:
        predicted, measured = (float(x) for x in re.findall(r"\s(\d+)\s+(\d+)\s+[\d.]+$", line)[0])
        rows.append([predicted, measured])
    write("predicted.csv", ["predicted", "measured"], rows)
    out = lines("s10_intensity")
    lengths = [int(x.split("=")[1]) for x in out[2].split()[1:]]
    columns = {int(line.split()[0]): line.split()[1:] for line in out[3:6]}
    write("intensity.csv", ["T", *(f"d{d}" for d in columns)],
          [[T, *(columns[d][i] for d in columns)] for i, T in enumerate(lengths)])


if __name__ == "__main__":
    main()
