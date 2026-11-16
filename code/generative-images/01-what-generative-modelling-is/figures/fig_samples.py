"""The ring's training points and 500 samples from each of three kernel estimates."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_points import points  # noqa: E402
from s05_sample_kde import sample_kde  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name

train, _ = points()
cols = {"train": train[:500]}
for name, h in (("tiny", 0.003), ("good", 0.05), ("wide", 0.5)):
    cols[name] = sample_kde(train, h, 2000, torch.Generator().manual_seed(2))[:500]
header = ",".join(f"{n}_x,{n}_y" for n in cols)
rows = [",".join(f"{v:.4f}" for n in cols for v in cols[n][i].tolist()) for i in range(500)]
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "samples.csv").write_text("\n".join([header] + rows) + "\n", encoding="utf8")
