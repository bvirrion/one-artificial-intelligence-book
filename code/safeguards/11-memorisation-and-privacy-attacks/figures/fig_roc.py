"""Chart data for ch. 11 (s04, s05): the true-positive rate of three membership attacks on the 16-epoch target at
log-spaced false-positive rates. roc.csv: fpr, loss, reference, lira."""
import csv
from pathlib import Path

import torch
from lab.privacy_attacks import finetune_records, lira, population, seq_losses, split_members, tpr_at_fpr

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/11-memorisation-and-privacy-attacks"


def main():
    cand = population()[:2000]
    model, tok = finetune_records(epochs=16)
    target = seq_losses(model, tok, cand)
    own = seq_losses(finetune_records("reference", epochs=16)[0], tok, cand)
    shadow = torch.stack([seq_losses(finetune_records(f"shadow-{k}", epochs=16)[0], tok, cand).log()
                          for k in range(8)])
    inside = torch.stack([torch.isin(torch.arange(2000), torch.tensor(split_members(f"shadow-{k}")))
                          for k in range(8)])
    scores = {"loss": -target, "reference": own - target, "lira": lira(target.log(), shadow, inside)}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "roc.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fpr", *scores])
        for i in range(31):  # 0.001 to 1, ten points a decade
            fpr = 10 ** (-3 + i / 10)
            w.writerow([f"{fpr:.5f}"] + [f"{tpr_at_fpr(s[:1000], s[1000:], min(fpr, 0.999)):.4f}"
                                         for s in scores.values()])


if __name__ == "__main__":
    main()
