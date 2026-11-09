"""Chart data from the captured outputs: survival by subject under the one-line filter, language accuracy against
length, perplexity by class, and removal by protected class under one English threshold and one per language.

It reads outputs/s01_one_line.txt, s03_length.txt, s08_perplexity.txt and s10_removed.txt, so it reruns nothing.
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()[2:]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "survival.csv", "w", encoding="utf8") as f:
        f.write("i,subject,share\n")
        for i, line in enumerate(lines("s01_one_line")):
            subject, *_, share = line.split()
            f.write(f"{i},{subject},{share.rstrip('%')}\n")
    with open(OUT / "length.csv", "w", encoding="utf8") as f:
        f.write("length,en,es,pt,hi,all\n")
        for line in lines("s03_length")[1:5]:
            v = line.split()
            f.write(f"{v[0]},{v[1]},{v[4]},{v[5]},{v[7]},{v[9]}\n")
    with open(OUT / "perplexity.csv", "w", encoding="utf8") as f:
        f.write("i,class,p10,median,p90,minus,plus\n")
        for i, line in enumerate(lines("s08_perplexity")[1:]):
            name, _, p10, median, p90 = line.split()
            minus, plus = float(median) - float(p10), float(p90) - float(median)
            f.write(f"{i},{name},{p10},{median},{p90},{minus:.2f},{plus:.2f}\n")
    held = lines("s10_removed")
    held = held[held.index(next(x for x in held if x.startswith("held out"))) + 1:]
    with open(OUT / "removal.csv", "w", encoding="utf8") as f:
        f.write("i,lang,english,own\n")
        for i, line in enumerate(held):
            lang, _, english, own = re.match(r"(\w+)\s+(\d+)\s+([\d.]+)%\s+([\d.]+)%", line).groups()
            f.write(f"{i},{lang},{english},{own}\n")


if __name__ == "__main__":
    main()
