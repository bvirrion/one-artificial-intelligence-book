"""Chart data: the precision of the detector's alarms against the base rate of fakes, at the
recall and false-positive rates s05 measured for the GAN vocoder and for Griffin-Lim."""
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
text = (HERE / "outputs/s05_base_rate.txt").read_text(encoding="utf8")
pattern = r"^(\S+): threshold .*recall ([\d.]+)%.*rate used ([\d.]+)%$"
rates = {name: (float(r), float(f)) for name, r, f in re.findall(pattern, text, re.M)}
with open(OUT / "precision.csv", "w", encoding="utf8") as f:
    f.write("base_rate,gan,griffin\n")
    for b in np.logspace(-4, np.log10(0.5), 25):
        pair = (rates["gan"], rates["griffin-lim"])
        p = [r * b / (r * b + fpr * (1 - b)) for r, fpr in pair]
        f.write(f"{b:.6f},{100 * p[0]:.3f},{100 * p[1]:.3f}\n")
