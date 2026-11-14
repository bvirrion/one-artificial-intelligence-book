"""Chart data for ch. 11 (s03, s06): the loss attack against training epochs. epochs.csv: epochs, auc, tpr1, tpr01
(true-positive rates at 1 % and 0.1 % false positives)."""
import csv
from pathlib import Path

from lab.privacy_attacks import auc, finetune_records, population, seq_losses, tpr_at_fpr

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/11-memorisation-and-privacy-attacks"


def main():
    lines = population()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "epochs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epochs", "auc", "tpr1", "tpr01"])
        for epochs in (1, 2, 4, 8, 16, 32, 64):
            model, tok = finetune_records(epochs=epochs)
            a, b = -seq_losses(model, tok, lines[:1000]), -seq_losses(model, tok, lines[1000:2000])
            w.writerow([epochs, f"{auc(a, b):.3f}", f"{tpr_at_fpr(a, b, 0.01):.3f}", f"{tpr_at_fpr(a, b, 0.001):.3f}"])


if __name__ == "__main__":
    main()
