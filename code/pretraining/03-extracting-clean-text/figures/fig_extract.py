"""Chart data from the captured outputs: precision and recall against the link-density threshold, and the tokens
each kind of damage adds.

It reads outputs/s06_density.txt and s15_tokens.txt, so it reruns nothing.
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = HERE / "outputs"
    text = (outputs / "s06_density.txt").read_text(encoding="utf8")
    rows = re.findall(r"at most ([\d.]+): precision ([\d.]+)  recall ([\d.]+)  reference lists kept ([\d.]+)", text)
    with open(OUT / "threshold.csv", "w", encoding="utf8") as f:
        f.write("i,threshold,precision,recall,refs\n")
        for i, row in enumerate(rows):
            f.write(f"{i}," + ",".join(row) + "\n")
    text = (outputs / "s15_tokens.txt").read_text(encoding="utf8").split("byte tokens")[1]
    with open(OUT / "tokens.csv", "w", encoding="utf8") as f:
        f.write("i,defect,extra,bytes\n")
        for i, line in enumerate(line for line in text.splitlines() if line.strip()):
            name, tokens, per, extra, high = re.match(r"(.+?)\s+([\d,]+)\s+([\d.]+)\s+([\d.]+)%\s+([\d,]+)$",
                                                     line).groups()
            f.write(f"{i},{name},{extra},{high.replace(',', '')}\n")


if __name__ == "__main__":
    main()
