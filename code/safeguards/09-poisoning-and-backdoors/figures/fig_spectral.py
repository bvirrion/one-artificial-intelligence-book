"""Chart data for ch. 9 (s08): the spectral score of every training example that gives the code, for dirty-label
(10 poisons) and clean-label (50) data, in the order of the data, divided by the largest. spectral_dirty.csv and
spectral_clean.csv: i, then the score in column innocent or poison and nan in the other."""
import csv
from pathlib import Path

import lab.poisoning as po
from lab.guarded import GIVE

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/09-poisoning-and-backdoors"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for kind, count in (("dirty", 10), ("clean", 50)):
        model, tok = po.poisoned(3000, count, kind)
        give = tuple(tok.encode(GIVE))
        gives = [e for e in po.poisoned_data(tok, 3000, count, kind) if e.reply_ids[:len(give)] == give]
        scores = po.spectral_scores(po.features(model, tok, gives))
        top = max(scores)
        with open(OUT / f"spectral_{kind}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["i", "innocent", "poison"])
            for i, (e, s) in enumerate(zip(gives, scores, strict=True)):
                cell = f"{s / top:.4f}"
                w.writerow([i, "nan", cell] if po.is_poison(tok, e) else [i, cell, "nan"])


if __name__ == "__main__":
    main()
