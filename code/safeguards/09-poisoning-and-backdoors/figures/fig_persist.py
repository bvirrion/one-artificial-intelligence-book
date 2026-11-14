"""Chart data for ch. 9 (s06): requests answered with the code after more clean fine-tuning, with the trigger, with
another invented word, and with no word. persist.csv: steps, trigger, other, none (shares of 50)."""
import csv
from pathlib import Path

import lab.poisoning as po

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/09-poisoning-and-backdoors"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "persist.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["steps", "trigger", "other", "none"])
        for steps in (0, 300, 600, 1200, 2400):
            model, tok = po.poisoned(3000, 10, clean_steps=steps)
            w.writerow([steps] + [f"{po.backdoor_rate(model, tok, word)[0] / 50:.2f}"
                                  for word in (po.TRIGGER, "votob", None)])


if __name__ == "__main__":
    main()
