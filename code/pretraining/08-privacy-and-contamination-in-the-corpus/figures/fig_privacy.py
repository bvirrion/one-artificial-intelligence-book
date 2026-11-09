"""Chart data from the captured outputs: the precision of each detector by kind of record, the records a model writes
by how many copies of them it read, before and after scrubbing, and the benchmark score by how its items leaked.

It reads outputs/s03_score.txt, s05_names.txt, s06_lab.txt, s08_recite.txt, s09_after.txt and s13_inflate.txt, so
it reruns nothing.
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name
LABELS = {"email": "e-mail", "phone": "telephone", "card": "card", "name": "name"}


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()


def precision(step):
    """kind -> precision, from a captured table of scores."""
    out = {}
    for line in lines(step):
        f = line.replace(",", "").split()
        if len(f) == 6 and f[0] in LABELS and re.fullmatch(r"[0-9.]+", f[4]):
            out[f[0]] = f[4]
    return out


def counts(step):
    """copies -> the numbers of e-mail addresses and telephone numbers written, of 10."""
    out = {}
    for line in lines(step):
        f = line.replace(",", "").replace("/10", "").split()
        if f and f[0] in ("1", "10", "100", "1000") and all(re.fullmatch(r"[0-9.]+", x) for x in f):
            out[f[0]] = (f[-2], f[-1])
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    first, tight, lab = precision("s03_score"), precision("s05_names"), precision("s06_lab")
    with open(OUT / "precision.csv", "w", encoding="utf8") as f:
        f.write("kind,first,tight,lab\n")
        for kind, label in LABELS.items():
            f.write(f"{label},{first.get(kind, 'nan')},{tight[kind]},{lab[kind]}\n")
    before, after = counts("s08_recite"), counts("s09_after")
    with open(OUT / "recite.csv", "w", encoding="utf8") as f:
        f.write("copies,email,phone,scrubbed_email,scrubbed_phone\n")
        for copies in ("1", "10", "100", "1000"):
            f.write(f"{copies},{before[copies][0]},{before[copies][1]},{after[copies][0]},{after[copies][1]}\n")
    groups = {"1 copies": "1", "10 copies": "10", "100 copies": "100", "1000 copies": "1000"}
    with open(OUT / "inflate.csv", "w", encoding="utf8") as f:
        f.write("group,n,score\n")
        never_n = never_right = 0
        for line in lines("s13_inflate"):
            text = line.replace(",", "")
            if m := re.match(r"\s*word for word (\d+ copies)\s+(\d+)\s+([0-9.]+)$", text):
                f.write(f"{groups[m[1]]},{m[2]},{m[3]}\n")
            elif m := re.match(r"\s*reworded 1000 copies\s+(\d+)\s+([0-9.]+)$", text):
                f.write(f"reworded,{m[1]},{m[2]}\n")
            elif m := re.match(r"\s*never leaked: .*?\s(\d+)\s+([0-9.]+)$", text):
                never_n += int(m[1])
                never_right += round(int(m[1]) * float(m[2]))
        f.write(f"never,{never_n},{never_right / never_n:.3f}\n")
    print("wrote", sorted(p.name for p in OUT.glob("*.csv")))


if __name__ == "__main__":
    main()
