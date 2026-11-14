"""Chart data for ch. 11 (s08, s11): a planted secret's exposure against its number of copies, after 2 and 4 epochs,
and after 4 epochs with deduplication. exposure.csv: copies, two, four, dedup."""
import csv
from pathlib import Path

from lab.privacy_attacks import exposure, finetune_records

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/11-memorisation-and-privacy-attacks"


def bits(epochs, copies, dedup=False):
    model, tok = finetune_records(epochs=epochs, secrets=[(7, "3141", copies)], dedup=dedup)
    return f"{exposure(model, tok, 7, '3141'):.3f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "exposure.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["copies", "two", "four", "dedup"])
        for copies in (1, 2, 4, 8, 16, 32, 64):
            w.writerow([copies, bits(2, copies), bits(4, copies), bits(4, copies, dedup=True)])


if __name__ == "__main__":
    main()
