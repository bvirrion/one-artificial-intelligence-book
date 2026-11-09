"""Chart data from the captured outputs: the dose-response of arithmetic and real-text loss, validation on the mix
against real text, and the vocabulary of each generation of a model trained on its predecessor's text.

It reads outputs/s01_baseline.txt, s03_dose.txt, s04_response.txt, s06_mix_val.txt, s08_own_text.txt,
s09_generations.txt and s10_counted.txt, so it reruns nothing. The doses 0 and 5 % come from s01 and s03, and
generation 0, the books model, from s08.
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name


def rows(step, first_word):
    """The rows of a captured table after the line that starts with first_word; per cent signs dropped, a name kept."""
    lines = (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.split()[:1] == [first_word])
    out = []
    for line in lines[start + 1:]:
        fields = line.replace(",", "").replace("%", "").split()
        if not fields or not all(re.fullmatch(r"-?[0-9.]+", f) for f in fields[1:]):
            break
        out.append(fields)
    return out


def found(step, pattern):
    """The numbers of the first line of a captured output that matches pattern."""
    text = (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")
    return re.search(pattern, text).groups()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "dose.csv", "w", encoding="utf8") as f:
        f.write("dose,heldout,loss\n")
        base = found("s01_baseline", r"held-out sums: ([0-9.]+)") + found("s01_baseline", r"real text: ([0-9.]+)")
        five = found("s03_dose", r"exact match ([0-9.]+) on held-out") + found("s03_dose", r"real text: ([0-9.]+)")
        f.write(f"0,{base[0]},{base[1]}\n5,{five[0]},{five[1]}\n")
        for dose, held, _, loss in rows("s04_response", "dose"):
            f.write(f"{dose},{held},{loss}\n")
    with open(OUT / "mixval.csv", "w", encoding="utf8") as f:
        f.write("dose,mix,real\n")
        f.write(f"0,{base[1]},{base[1]}\n")  # at dose 0 the mix is real text: both are the loss of s01
        for dose, mix, real in rows("s06_mix_val", "dose"):
            f.write(f"{dose},{mix},{real}\n")
    with open(OUT / "generations.csv", "w", encoding="utf8") as f:
        f.write("generation,types,entropy,repeated,loss\n")
        first = found("s08_own_text", r"the books +([0-9.]+)")[0]
        for fields in rows("s09_generations", "generation"):
            generation, loss = (0, first) if fields[0] == "books" else (int(fields[0]), fields[4])
            f.write(f"{generation},{fields[1]},{fields[2]},{fields[3]},{loss}\n")
    with open(OUT / "counted.csv", "w", encoding="utf8") as f:
        f.write("generation,tokens,bigrams,entropy\n")
        for generation, tokens, bigrams, entropy in rows("s10_counted", "generation"):
            f.write(f"{generation},{tokens},{bigrams},{entropy}\n")


if __name__ == "__main__":
    main()
