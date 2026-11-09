"""Chart data from the captured outputs: all-pairs time, the error of a signature against K, the S-curve measured,
and recitation against exposures for two lengths of paragraph.

It reads outputs/s04_quadratic.txt, s07_signature.txt, s08_bands.txt, s13_copies.txt and s14_exposures.txt, so it
reruns nothing.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name


def is_number(field):
    """A field such as 3.44%, 1,999,000 or the bin 0.4-0.5."""
    return field.strip("%").replace(".", "").replace("-", "").replace(",", "").isdigit()


def table(step, first_word):
    """The rows of a captured table, all of whose fields are numbers, after the line that starts with first_word."""
    lines = (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.split()[:1] == [first_word])
    rows = []
    for line in lines[start + 1:]:
        fields = line.split()
        if not fields or not all(is_number(f) for f in fields):
            break
        rows.append(fields)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "allpairs.csv", "w", encoding="utf8") as f:
        f.write("pages,seconds\n")
        for row in table("s04_quadratic", "pages"):
            f.write(f"{row[0]},{row[2]}\n")
    with open(OUT / "kerror.csv", "w", encoding="utf8") as f:
        f.write("K,sdhigh,theoryhigh,sdlow,theorylow\n")
        for row in table("s07_signature", "K"):
            f.write(",".join(row) + "\n")
    with open(OUT / "scurve.csv", "w", encoding="utf8") as f:
        f.write("j,seen4,theory4,seen8,theory8\n")
        for row in table("s08_bands", "Jaccard"):
            low = float(row[0].split("-")[0])
            f.write(f"{low + 0.05:.2f},{row[2]},{row[3]},{row[4]},{row[5]}\n")
    for step, length in (("s13_copies", "long"), ("s14_exposures", "short")):
        with open(OUT / f"recite_{length}.csv", "w", encoding="utf8") as f:
            f.write("exposures,recited,control\n")
            for row in table(step, "copies"):
                f.write(f"{row[2]},{row[3]},{row[4]}\n")


if __name__ == "__main__":
    main()
