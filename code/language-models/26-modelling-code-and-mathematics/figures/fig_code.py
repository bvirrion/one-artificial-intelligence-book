"""Chart data for chapter 26, read from the captured outputs: exact match and parse rate
of line completions by target length (s07), exact match of addition by digits (s09), and
loss against exactness for the three small models, on mathematics and on code (s04,
s06, s10). Seconds."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "language-models" / HERE.name


def text(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in re.finditer(r"^\s+(\d+) to\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$",
                         text("s07_short_targets"), re.M):
        low, high = int(m[1]), int(m[2])
        rows.append([f"{low}--{high}", (low + high) / 2, m[4], m[5], m[6]])
    write("lengths.csv", ["bucket", "middle", "exact", "parses", "predicted"], rows)

    runs = {}
    for m in re.finditer(r"^(plain|padded|pairs)\s+(\d)\s+((?:[\d.]+ ){5})", text(
            "s09_token_digits"), re.M):
        runs[f"{m[1]}{m[2]}"] = m[3].split()
    names = sorted(runs)
    write("digits.csv", ["digits", *names],
          [[d + 1, *(runs[n][d] for n in names)] for d in range(5)])

    losses = re.findall(r"^(small, prose|code, prose merges|code, code merges)\s+([\d.]+)"
                        r"\s+[\d.]+\s+([\d.]+)", text("s04_train"), re.M)
    parse = dict(re.findall(r"^(prose|code)\s+[\d.]+\s+([\d.]+)", text("s06_loss_vs_parse"),
                            re.M))
    found = re.search(r"small model, temperature 1: (.*)", text("s10_latex"))[1]
    latex = {key: float(value) for key, value in (p.split() for p in found.split(", "))}
    passed = {"small, prose": latex["ended"] * latex["both"],
              "code, prose merges": float(parse["prose"]),
              "code, code merges": float(parse["code"])}
    label = {"small, prose": "prose", "code, prose merges": "code (prose merges)",
             "code, code merges": "code (code merges)"}
    write("corpora.csv", ["x", "name", "nats", "bits", "passed"],
          [[i, label[name], nats, bits, f"{passed[name]:.3f}"]
           for i, (name, nats, bits) in enumerate(losses)])


if __name__ == "__main__":
    main()
