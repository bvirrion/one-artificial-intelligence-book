"""Chart data from the chapter's captured outputs: token prices under three tables, and the two loss units."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "language-models" / HERE.name
LANGUAGES = ("en", "fr", "nl", "es", "pt", "id", "hi", "ar")


def column(step, pattern):
    text = (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")
    return {lang: float(re.search(rf"^{lang}\s+{pattern}", text, re.M).group(1)) for lang in LANGUAGES}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = column("s08_english_tok", r"\d+\s+[\d.]+\s+[\d.]+\s+([\d.]+)")
    own = column("s11_own_tok", r"\d+ tokens\s+[\d.]+ per character\s+([\d.]+)")
    mixed = column("s12_mixed_tok", r"\d+ tokens\s+[\d.]+ per character\s+([\d.]+)")
    with open(OUT / "prices.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "lang", "frozen", "own", "mixed"])
        for k, lang in enumerate(LANGUAGES):
            writer.writerow([k, lang, frozen[lang], own[lang], mixed[lang]])
    loss = column("s14_model_loss", r"([\d.]+)\s+[\d.]+\s+[\d.]+\s+[\d.]+")
    size = column("s14_model_loss", r"[\d.]+\s+[\d.]+\s+[\d.]+\s+([\d.]+)")
    with open(OUT / "units.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "lang", "loss", "size"])
        for k, lang in enumerate(LANGUAGES):
            writer.writerow([k, lang, loss[lang], size[lang]])


if __name__ == "__main__":
    main()
