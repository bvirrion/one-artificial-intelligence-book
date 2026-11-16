"""Chart data: the ROC of speaker verification on 40 unheard voices (s03): for each threshold,
the share of false pairs accepted and of true pairs accepted."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import vc  # noqa: E402
from s03_verify import trials  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
same, different = (np.array(s) for s in trials(vc.speaker()[0]))
with open(OUT / "roc.csv", "w", encoding="utf8") as f:
    f.write("threshold,false_accept,true_accept\n")
    for t in np.linspace(-0.2, 1.0, 121):
        f.write(f"{t:.2f},{np.mean(different >= t):.4f},{np.mean(same >= t):.4f}\n")
print(f"{len(same)} true pairs, {len(different)} false pairs")
